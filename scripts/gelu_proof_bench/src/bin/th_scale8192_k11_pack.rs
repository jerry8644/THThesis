//! Pack the fixed-batch exact TH GELU circuit into 2,048 rows.
//! The mixed verification key fixes the batch's reuse wiring. Every public
//! position is copy-constrained to its own verified value, including duplicates.
use ff::Field;
use halo2_proofs::{
    circuit::{Cell as AssignedCell, Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{
        create_proof, keygen_pk, keygen_vk, verify_proof, Advice, Circuit, Column,
        ConstraintSystem, Error, Expression, Fixed, Instance, Selector, TableColumn, VerifyingKey,
    },
    poly::{
        commitment::Params,
        kzg::{
            commitment::{KZGCommitmentScheme, ParamsKZG},
            multiopen::{ProverSHPLONK, VerifierSHPLONK},
            strategy::SingleStrategy,
        },
        Rotation,
    },
    transcript::{
        Blake2bRead, Blake2bWrite, Challenge255, TranscriptReadBuffer, TranscriptWriterBuffer,
    },
    SerdeFormat,
};
use rand::rngs::OsRng;
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path, sync::OnceLock, time::Instant};

const BASE: usize = 2048;
const MAPPING_WIDTH: usize = 4096;
const CONVERSION_LOG2: u32 = 10;
const CONVERSION_ROWS: usize = (1 << CONVERSION_LOG2) + 1;
const CENTRAL_WIDTH: i64 = 2048;
const TAIL_WIDTH: i64 = 491520;
const CENTRAL_DEN: i128 = 32 * (CENTRAL_WIDTH as i128).pow(3);
const DEN: i128 = 32 * (TAIL_WIDTH as i128).pow(3);
const BIAS: i64 = 1 << 20;
const WIDE_RADICES: [usize; 6] = [BASE, BASE, BASE, BASE, 1000, 216];
const CENTRAL_RADICES: [usize; 4] = [BASE, BASE, BASE, 32];
const DIGIT_BASES: [usize; 4] = [BASE, 1000, 216, 32];

#[derive(Clone, Copy)]
struct Setup {
    gelu_lanes: usize,
    lanes: usize,
    public_lanes: usize,
    split: bool,
    window: bool,
    direct_output: bool,
}
static SETUP: OnceLock<Setup> = OnceLock::new();
fn setup() -> Setup {
    *SETUP.get().unwrap()
}
impl Setup {
    fn radices(self, lane: usize) -> &'static [usize] {
        if self.split && lane > 0 {
            &CENTRAL_RADICES
        } else {
            &WIDE_RADICES
        }
    }
    fn den(self, lane: usize) -> i128 {
        if self.split && lane > 0 {
            CENTRAL_DEN
        } else {
            DEN
        }
    }
    fn prefix(self) -> usize {
        if self.window {
            2
        } else {
            4
        }
    }
    fn stride(self, lane: usize) -> usize {
        self.prefix() + self.radices(lane).len()
    }
    fn start(self, lane: usize) -> usize {
        (0..lane).map(|j| self.stride(j)).sum()
    }
    fn formula_end(self) -> usize {
        self.start(self.gelu_lanes)
    }
    fn x(self, j: usize) -> usize {
        self.formula_end() + j
    }
    fn y(self, j: usize) -> usize {
        self.formula_end() + self.lanes + j
    }
    fn work_columns(self) -> usize {
        self.x(self.lanes - 1) + 1 + if self.direct_output { 0 } else { self.lanes }
    }
    fn formula_rows(self, n: usize) -> usize {
        n.div_ceil(self.gelu_lanes)
    }
}
fn range_key(x: Expression<Fr>, base: usize) -> Expression<Fr> {
    x.clone() * (x - constant((base - 1) as i64))
}
fn digit_column(radix: usize) -> usize {
    DIGIT_BASES.iter().position(|&r| r == radix).unwrap()
}
fn field(x: i64) -> Fr {
    if x < 0 {
        -Fr::from(x.unsigned_abs())
    } else {
        Fr::from(x as u64)
    }
}
fn wide_field(n: i128) -> Fr {
    let bits = n.unsigned_abs();
    let lo = Fr::from(bits as u64);
    let hi = Fr::from((bits >> 64) as u64) * Fr::from(2).pow_vartime([64]);
    if n < 0 {
        -(lo + hi)
    } else {
        lo + hi
    }
}
fn constant(x: i64) -> Expression<Fr> {
    Expression::Constant(field(x))
}

#[derive(Clone, Deserialize)]
struct Segment {
    kind: i64,
    left: i64,
    width: i64,
    coefficients: [i64; 4],
    left_value: i64,
    right_value: i64,
}
impl Segment {
    fn value_and_remainder(&self, x: i64) -> (i64, i128) {
        let t = i128::from(x - self.left);
        let w = i128::from(self.width);
        if t == 0 {
            return (self.left_value, 0);
        }
        if t == w {
            return (self.right_value, 0);
        }
        let [a, b, c, d] = self.coefficients.map(i128::from);
        let n = ((d * t + c * w) * t + b * w * w) * t + a * w.pow(3);
        let den = 32 * w.pow(3);
        (n.div_euclid(den) as i64, n.rem_euclid(den) * (DEN / den))
    }
}
#[derive(Clone, Copy, Deserialize)]
struct Claim {
    kind: i64,
    x: i64,
    y: i64,
}
#[derive(Clone, Deserialize)]
struct Case {
    cells: Vec<Segment>,
    inputs: Vec<Claim>,
}
#[derive(Deserialize)]
struct Mapping {
    representatives: Vec<i64>,
    groups: Vec<Group>,
}
#[derive(Deserialize)]
struct Group {
    lo: i64,
    hi: i64,
    representative: i64,
    inputs: Vec<i64>,
}
#[derive(Clone, Copy)]
struct Conversion {
    lo: i64,
    hi: i64,
    representative: usize,
    claim: Claim,
}
#[derive(Clone)]
struct Batch {
    cells: Vec<Segment>,
    formulas: Vec<Claim>,
    conversions: Vec<Vec<Conversion>>,
    // (GELU or conversion, logical row, lane) for every original public pair.
    bindings: Vec<(bool, usize, usize)>,
}
fn segment(cells: &[Segment], x: i64) -> usize {
    let i = cells.partition_point(|c| c.left + c.width < x);
    assert!(i < cells.len() && cells[i].left <= x);
    i
}
impl Batch {
    fn new(case: &Case, map: Mapping) -> Self {
        let settings = setup();
        assert_eq!(case.cells.len(), 34);
        for c in &case.cells {
            assert_eq!(c.kind, 1);
            assert!([TAIL_WIDTH, CENTRAL_WIDTH].contains(&c.width));
            assert!(
                c.coefficients.iter().map(|v| v.unsigned_abs()).sum::<u64>() < 32 * BIAS as u64
            );
            assert!(c.left_value.abs() < BIAS && c.right_value.abs() < BIAS);
        }
        assert!(case
            .cells
            .windows(2)
            .all(|c| c[0].left + c[0].width == c[1].left && c[0].right_value == c[1].left_value));
        let unique: BTreeMap<_, _> = case.inputs.iter().map(|r| (r.x, *r)).collect();
        assert!(case
            .inputs
            .iter()
            .all(|r| r.kind == 1 && unique[&r.x].y == r.y));
        let mut formulas: Vec<_> = map.representatives.iter().map(|x| unique[x]).collect();
        if settings.split {
            let (tail, central): (Vec<_>, Vec<_>) = formulas
                .into_iter()
                .partition(|r| case.cells[segment(&case.cells, r.x)].width == TAIL_WIDTH);
            assert_eq!(tail.len(), 2);
            let total = tail.len() + central.len();
            let mut tail = tail.into_iter();
            let mut central = central.into_iter();
            formulas = (0..total)
                .map(|i| {
                    if i % settings.gelu_lanes == 0 {
                        if let Some(r) = tail.next() {
                            return r;
                        }
                    }
                    central.next().unwrap()
                })
                .collect();
        }
        let representatives: BTreeMap<_, _> =
            formulas.iter().enumerate().map(|(i, r)| (r.x, i)).collect();
        let mut route: BTreeMap<_, _> = representatives
            .iter()
            .map(|(&x, &i)| (x, (true, i, 0)))
            .collect();
        assert_eq!(route.len(), 6376);
        let mut conversions = vec![];
        let mut across_groups = vec![];
        for group in map.groups {
            let representative = representatives[&group.representative];
            let cell = segment(&case.cells, group.representative);
            assert_eq!(cell, segment(&case.cells, group.lo));
            assert_eq!(cell, segment(&case.cells, group.hi));
            assert!((0..MAPPING_WIDTH as i64).contains(&(group.hi - group.lo)));
            let y = formulas[representative].y;
            for x in group.lo..=group.hi {
                assert_eq!(case.cells[cell].value_and_remainder(x).0, y);
            }
            let jobs: Vec<_> = group
                .inputs
                .iter()
                .map(|x| {
                    assert!((group.lo..=group.hi).contains(x));
                    assert_eq!(unique[x].y, y);
                    let mut lo = group.lo;
                    let hi = loop {
                        let remaining = (group.hi - lo + 1) as u64;
                        let size = 1_i64
                            << ((u64::BITS - 1 - remaining.leading_zeros()).min(CONVERSION_LOG2));
                        if *x < lo + size {
                            break lo + size - 1;
                        }
                        lo += size;
                    };
                    Conversion {
                        lo,
                        hi,
                        representative,
                        claim: unique[x],
                    }
                })
                .collect();
            across_groups.extend(jobs);
        }
        conversions.extend(across_groups.chunks(settings.lanes).map(<[_]>::to_vec));
        for (row, jobs) in conversions.iter().enumerate() {
            for (lane, job) in jobs.iter().enumerate() {
                assert!(route.insert(job.claim.x, (false, row, lane)).is_none());
            }
        }
        assert_eq!(route.len(), 20866);
        let bindings = case.inputs.iter().map(|r| route[&r.x]).collect();
        Self {
            cells: case.cells.clone(),
            formulas,
            conversions,
            bindings,
        }
    }
    fn rows(&self) -> usize {
        setup()
            .formula_rows(self.formulas.len())
            .max(self.conversions.len())
    }
    fn k(&self) -> u32 {
        let height = self
            .rows()
            .max(self.bindings.len().div_ceil(setup().public_lanes))
            .max(CONVERSION_ROWS);
        (height + 64).next_power_of_two().trailing_zeros()
    }
}
fn append_digits(values: &mut Vec<Fr>, radices: &[usize], mut n: i128) {
    assert!(n >= 0);
    for &b in radices {
        values.push(Fr::from((n % b as i128) as u64));
        n /= b as i128;
    }
    assert_eq!(n, 0);
}
fn formula_values(c: &Segment, claim: Claim, lane: usize) -> Vec<Fr> {
    let cfg = setup();
    let (_, normalized) = c.value_and_remainder(claim.x);
    let ratio = DEN / cfg.den(lane);
    assert_eq!(normalized % ratio, 0);
    let mut vals = vec![field(claim.x), field(claim.y)];
    if !cfg.window {
        append_digits(&mut vals, &[BASE, BASE], i128::from(claim.y + BIAS));
    }
    append_digits(&mut vals, cfg.radices(lane), normalized / ratio);
    vals
}
#[derive(Clone, Debug)]
struct Config {
    advice: Vec<Column<Advice>>,
    q: Vec<Selector>,
    rep: Vec<Column<Fixed>>,
    coeff: Vec<[Column<Fixed>; 8]>,
    bounds: Vec<[Column<Fixed>; 2]>,
    convert: Vec<Selector>,
    ranges: [TableColumn; 4],
    tagged: [TableColumn; 2],
    public: Vec<[Column<Instance>; 2]>,
}
impl Circuit<Fr> for Batch {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        self.clone()
    }
    fn configure(cs: &mut ConstraintSystem<Fr>) -> Config {
        let cfg = setup();
        let advice = (0..cfg.work_columns())
            .map(|_| cs.advice_column())
            .collect::<Vec<_>>();
        let q: Vec<_> = (0..cfg.gelu_lanes).map(|_| cs.complex_selector()).collect();
        let rep: Vec<_> = (0..cfg.gelu_lanes).map(|_| cs.fixed_column()).collect();
        let coeff: Vec<[Column<Fixed>; 8]> = (0..cfg.gelu_lanes)
            .map(|_| std::array::from_fn(|_| cs.fixed_column()))
            .collect();
        let bounds: Vec<[Column<Fixed>; 2]> = (0..cfg.lanes)
            .map(|_| std::array::from_fn(|_| cs.fixed_column()))
            .collect();
        let convert: Vec<_> = (0..cfg.lanes).map(|_| cs.complex_selector()).collect();
        let ranges: [TableColumn; 4] = std::array::from_fn(|_| cs.lookup_table_column());
        let tagged: [TableColumn; 2] = std::array::from_fn(|_| cs.lookup_table_column());
        let public: Vec<[Column<Instance>; 2]> = (0..cfg.public_lanes)
            .map(|_| std::array::from_fn(|_| cs.instance_column()))
            .collect();
        for pair in &public {
            for &col in pair {
                cs.enable_equality(col);
            }
        }
        for j in 0..cfg.lanes {
            cs.enable_equality(advice[cfg.x(j)]);
            if !cfg.direct_output {
                cs.enable_equality(advice[cfg.y(j)]);
            }
            cs.lookup("input inside fixed conversion subrange", |m| {
                let s = m.query_selector(convert[j]);
                let x = m.query_advice(advice[cfg.x(j)], Rotation::cur());
                let lo = m.query_fixed(bounds[j][0], Rotation::cur());
                let hi = m.query_fixed(bounds[j][1], Rotation::cur());
                vec![
                    (
                        s.clone() * (hi.clone() - lo.clone() + constant(1)),
                        tagged[0],
                    ),
                    (s * (x.clone() - lo) * (x - hi), tagged[1]),
                ]
            });
        }
        for j in 0..cfg.gelu_lanes {
            let a = &advice[cfg.start(j)..cfg.start(j) + cfg.stride(j)];
            for &col in &a[..2] {
                cs.enable_equality(col);
            }
            let fixed = coeff[j];
            let s = q[j];
            if cfg.window {
                cs.lookup("bounded quotient", |m| {
                    let y = m.query_advice(a[1], Rotation::cur());
                    let start = m.query_fixed(fixed[7], Rotation::cur());
                    vec![(m.query_selector(s) * range_key(y - start, BASE), ranges[0])]
                });
            } else {
                for &col in &a[2..4] {
                    cs.lookup("bounded quotient digit", |m| {
                        vec![(
                            m.query_selector(s)
                                * range_key(m.query_advice(col, Rotation::cur()), BASE),
                            ranges[0],
                        )]
                    });
                }
            }
            let radices = cfg.radices(j);
            for (&radix, &col) in radices.iter().zip(&a[cfg.prefix()..]) {
                cs.lookup("bounded remainder digit", |m| {
                    vec![(
                        m.query_selector(s)
                            * range_key(m.query_advice(col, Rotation::cur()), radix),
                        ranges[digit_column(radix)],
                    )]
                });
            }
            cs.create_gate("exact TH GELU and endpoint output", |m| {
                let enable = m.query_selector(s);
                let x = m.query_advice(a[0], Rotation::cur());
                let y = m.query_advice(a[1], Rotation::cur());
                let rep = m.query_fixed(rep[j], Rotation::cur());
                let t = x.clone() - m.query_fixed(fixed[0], Rotation::cur());
                let c: Vec<_> = fixed[1..5]
                    .iter()
                    .map(|&col| m.query_fixed(col, Rotation::cur()))
                    .collect();
                let branch = m.query_fixed(fixed[5], Rotation::cur());
                let endpoint = m.query_fixed(fixed[6], Rotation::cur());
                let r = radices.iter().zip(&a[cfg.prefix()..]).rev().fold(
                    constant(0),
                    |r, (&radix, &col)| {
                        r * constant(radix as i64) + m.query_advice(col, Rotation::cur())
                    },
                );
                let den = constant(cfg.den(j) as i64);
                let n = ((c[3].clone() * t.clone() + c[2].clone()) * t.clone() + c[1].clone()) * t
                    + c[0].clone();
                let mut checks = vec![
                    enable.clone() * (x - rep),
                    enable.clone() * branch.clone() * (n - y.clone() * den - r),
                    enable.clone() * (constant(1) - branch) * (y.clone() - endpoint),
                ];
                if !cfg.window {
                    let y_lo = m.query_advice(a[2], Rotation::cur());
                    let y_hi = m.query_advice(a[3], Rotation::cur());
                    checks
                        .push(enable * (y_lo + constant(BASE as i64) * y_hi - y - constant(BIAS)));
                }
                checks
            });
        }
        Config {
            advice,
            q,
            rep,
            coeff,
            bounds,
            convert,
            ranges,
            tagged,
            public,
        }
    }
    fn synthesize(&self, c: Config, mut lay: impl Layouter<Fr>) -> Result<(), Error> {
        lay.assign_table(
            || "folded integer ranges",
            |mut table| {
                for (i, &col) in c.ranges.iter().enumerate() {
                    let radix = DIGIT_BASES[i];
                    for n in 0..BASE / 2 {
                        table.assign_cell(
                            || "folded digit",
                            col,
                            n,
                            || {
                                let x = field((n % radix.div_ceil(2)) as i64);
                                Value::known(x * (x - field((radix - 1) as i64)))
                            },
                        )?;
                    }
                }
                Ok(())
            },
        )?;
        {
            let [tag, value] = c.tagged;
            lay.assign_table(
                || "width-tagged paired distance",
                |mut table| {
                    for col in [tag, value] {
                        table.assign_cell(|| "disabled", col, 0, || Value::known(Fr::ZERO))?;
                    }
                    let mut row = 1;
                    for k in 0..=CONVERSION_LOG2 {
                        let width = 1usize << k;
                        for u in 0..width.div_ceil(2) {
                            table.assign_cell(
                                || "interval width",
                                tag,
                                row,
                                || Value::known(Fr::from(width as u64)),
                            )?;
                            table.assign_cell(
                                || "paired distance",
                                value,
                                row,
                                || {
                                    let x = field(u as i64);
                                    Value::known(x * (x - field((width - 1) as i64)))
                                },
                            )?;
                            row += 1;
                        }
                    }
                    assert_eq!(row, CONVERSION_ROWS);
                    Ok(())
                },
            )?;
        }
        let (formulas, conversions) = lay.assign_region(
            || "GELU and range checks",
            |mut reg| {
                let cfg = setup();
                let mut formulas = Vec::with_capacity(self.formulas.len());
                for (i, &claim) in self.formulas.iter().enumerate() {
                    let row = i / cfg.gelu_lanes;
                    let lane = i % cfg.gelu_lanes;
                    let offset = cfg.start(lane);
                    c.q[lane].enable(&mut reg, row)?;
                    reg.assign_fixed(
                        || "representative input",
                        c.rep[lane],
                        row,
                        || Value::known(field(claim.x)),
                    )?;
                    let seg = &self.cells[segment(&self.cells, claim.x)];
                    let w = i128::from(seg.width);
                    let (norm, rem) = (
                        cfg.den(lane) / (32 * w.pow(3)),
                        cfg.den(lane) % (32 * w.pow(3)),
                    );
                    assert_eq!(rem, 0);
                    let [a, b, cubic2, d] = seg.coefficients.map(i128::from);
                    let t = claim.x - seg.left;
                    let interior = i128::from(t != 0 && t != seg.width);
                    let endpoint = if t == 0 {
                        seg.left_value
                    } else {
                        seg.right_value
                    };
                    // The window limits the quotient size. The cubic gate still
                    // determines the exact output and verifies its remainder.
                    let anchor =
                        seg.value_and_remainder(claim.x).0.div_euclid(BASE as i64) * BASE as i64;
                    assert!(anchor.abs() <= BIAS);
                    let fixed = [
                        i128::from(seg.left),
                        a * w.pow(3) * norm,
                        b * w * w * norm,
                        cubic2 * w * norm,
                        d * norm,
                        interior,
                        i128::from(endpoint),
                        i128::from(anchor),
                    ];
                    for (&col, n) in c.coeff[lane].iter().zip(fixed) {
                        reg.assign_fixed(
                            || "TH interval constant",
                            col,
                            row,
                            || Value::known(wide_field(n)),
                        )?;
                    }
                    let mut inputs = None;
                    let mut outputs = None;
                    for (j, (&col, v)) in c.advice[offset..offset + cfg.stride(lane)]
                        .iter()
                        .zip(formula_values(seg, claim, lane))
                        .enumerate()
                    {
                        let cell = reg.assign_advice(|| "formula", col, row, || Value::known(v))?;
                        if j == 0 {
                            inputs = Some(cell.cell());
                        }
                        if j == 1 {
                            outputs = Some(cell.cell());
                        }
                    }
                    formulas.push([inputs.unwrap(), outputs.unwrap()]);
                }
                let mut conversions = Vec::with_capacity(self.conversions.len());
                for (i, jobs) in self.conversions.iter().enumerate() {
                    let row = i;
                    let mut routed: Vec<[AssignedCell; 2]> = Vec::with_capacity(jobs.len());
                    for (lane, job) in jobs.iter().enumerate() {
                        c.convert[lane].enable(&mut reg, row)?;
                        for (&col, v) in c.bounds[lane].iter().zip([job.lo, job.hi]) {
                            reg.assign_fixed(
                                || "range bound",
                                col,
                                row,
                                || Value::known(field(v)),
                            )?;
                        }
                        let input = reg
                            .assign_advice(
                                || "converted input",
                                c.advice[cfg.x(lane)],
                                row,
                                || Value::known(field(job.claim.x)),
                            )?
                            .cell();
                        let rep = formulas[job.representative][1];
                        let output = if cfg.direct_output {
                            rep
                        } else {
                            let cell = reg
                                .assign_advice(
                                    || "representative output",
                                    c.advice[cfg.y(lane)],
                                    row,
                                    || Value::known(field(self.formulas[job.representative].y)),
                                )?
                                .cell();
                            reg.constrain_equal(cell, rep)?;
                            cell
                        };
                        routed.push([input, output]);
                    }
                    conversions.push(routed);
                }
                Ok((formulas, conversions))
            },
        )?;
        for (i, &(formula, row, lane)) in self.bindings.iter().enumerate() {
            let pair = if formula {
                formulas[row]
            } else {
                conversions[row][lane]
            };
            for (&cell, col) in pair.iter().zip(c.public[i % setup().public_lanes]) {
                lay.constrain_instance(cell, col, i / setup().public_lanes)?;
            }
        }
        Ok(())
    }
}

fn public(case: &Case) -> Vec<Vec<Fr>> {
    let mut columns = vec![vec![]; 2 * setup().public_lanes];
    for (i, claim) in case.inputs.iter().enumerate() {
        let lane = i % setup().public_lanes;
        columns[2 * lane].push(field(claim.x));
        columns[2 * lane + 1].push(field(claim.y));
    }
    columns
}
fn verify(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    bytes: &[u8],
    public: &[Vec<Fr>],
) -> Result<(), Error> {
    let instances: Vec<_> = public.iter().map(Vec::as_slice).collect();
    let mut reader = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(bytes);
    verify_proof::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<'_, Bn256>,
        Challenge255<G1Affine>,
        Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
        SingleStrategy<_>,
    >(
        params,
        vk,
        SingleStrategy::new(params),
        &[instances.as_slice()],
        &mut reader,
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        8,
        "ACTION CASE OUT PARAM_FILE overlay|overlay-mixed LANES MAPPING"
    );
    let (action, out) = (&args[1], Path::new(&args[3]));
    assert_eq!(args[5], "overlay-mixed");
    let lanes: usize = args[6].parse()?;
    let public_lanes: usize = std::env::var("TH_K11_PUBLIC_LANES")
        .unwrap_or_else(|_| "19".into())
        .parse()?;
    let gelu_lanes: usize = std::env::var("TH_K11_GELU_LANES")
        .unwrap_or_else(|_| "4".into())
        .parse()?;
    let k: u32 = std::env::var("TH_PACK_EXPONENT")
        .unwrap_or_else(|_| "11".into())
        .parse()?;
    assert!([11, 12].contains(&k));
    assert!(
        (4..=16).contains(&lanes)
            && (10..=25).contains(&public_lanes)
            && (2..=8).contains(&gelu_lanes)
    );
    SETUP
        .set(Setup {
            gelu_lanes,
            split: std::env::var("TH_K11_SPLIT").as_deref() != Ok("0"),
            window: std::env::var("TH_K11_WINDOW").as_deref() != Ok("0"),
            direct_output: std::env::var("TH_K11_DIRECT_OUTPUT").as_deref() != Ok("0"),
            lanes,
            public_lanes,
        })
        .ok()
        .unwrap();
    assert_eq!(
        WIDE_RADICES.iter().map(|&v| v as i128).product::<i128>(),
        DEN
    );
    assert_eq!(
        CENTRAL_RADICES.iter().map(|&v| v as i128).product::<i128>(),
        CENTRAL_DEN
    );
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    assert!(case.inputs.iter().all(|r| r.kind == 1));
    let claims = public(&case);
    if action == "verify" {
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(&args[4])?,
            SerdeFormat::Processed,
        )?;
        assert_eq!(params.k(), k);
        let vk = VerifyingKey::<G1Affine>::read::<_, Batch>(
            &mut fs::File::open(out.join("vk.bin"))?,
            SerdeFormat::Processed,
        )?;
        let proof = fs::read(out.join("formal.proof"))?;
        verify(&params, &vk, &proof, &claims)?;
        verify(&params, &vk, &fs::read(out.join("warmup.proof"))?, &claims)?;
        let mut seen = BTreeMap::new();
        let (earlier, duplicate) = case
            .inputs
            .iter()
            .enumerate()
            .find_map(|(i, r)| seen.insert(r.x, i).map(|j| (j, i)))
            .unwrap();
        let map: Mapping = serde_json::from_slice(&fs::read(&args[7])?)?;
        let first_converted = case
            .inputs
            .iter()
            .position(|r| r.x == map.groups[0].inputs[0])
            .unwrap();
        let positions = std::collections::BTreeSet::from([
            earlier,
            duplicate,
            first_converted,
            0,
            case.inputs.len() - 1,
        ]);
        for &i in &positions {
            for j in 0..2 {
                let mut bad = claims.clone();
                bad[2 * (i % setup().public_lanes) + j][i / setup().public_lanes] += Fr::ONE;
                assert!(
                    verify(&params, &vk, &proof, &bad).is_err(),
                    "accepted altered claim"
                );
            }
        }
        let mut swapped = claims.clone();
        let a = case.inputs[0];
        let b = case.inputs[1];
        assert_ne!(a.x, b.x);
        swapped[0][0] = field(b.x);
        swapped[1][0] = field(b.y);
        swapped[2][0] = field(a.x);
        swapped[3][0] = field(a.y);
        assert!(
            verify(&params, &vk, &proof, &swapped).is_err(),
            "accepted swapped positions"
        );
        fs::write(
            out.join("verification.json"),
            serde_json::to_vec_pretty(
                &json!({"passed":true,"formal_proofs":1,"altered_positions":positions,"altered_claims_rejected":2*positions.len()+1}),
            )?,
        )?;
        return Ok(());
    }
    let start = Instant::now();
    let mapping = serde_json::from_slice(&fs::read(&args[7])?)?;
    let batch = Batch::new(&case, mapping);
    let prepare_seconds = start.elapsed().as_secs_f64();
    assert_eq!(batch.k(), k);
    if action == "audit" {
        MockProver::run(k, &batch, claims.clone())?.assert_satisfied();
        let mut wrong = claims;
        wrong[0][0] += Fr::ONE;
        assert!(MockProver::run(k, &batch, wrong)?.verify().is_err());
        let mut bad = batch.clone();
        let old_x = batch.conversions[0][0].claim.x;
        bad.conversions[0][0].claim.x = bad.conversions[0][0].hi + 1;
        let mut altered = case.clone();
        for claim in &mut altered.inputs {
            if claim.x == old_x {
                claim.x = bad.conversions[0][0].claim.x;
            }
        }
        assert!(MockProver::run(k, &bad, public(&altered))?
            .verify()
            .is_err());
        let used: std::collections::BTreeSet<_> = batch
            .conversions
            .iter()
            .flatten()
            .map(|job| job.representative)
            .collect();
        for at_boundary in [false, true] {
            let (index, claim) = batch
                .formulas
                .iter()
                .enumerate()
                .find(|(i, claim)| {
                    let cell = &case.cells[segment(&case.cells, claim.x)];
                    let endpoint = claim.x == cell.left || claim.x == cell.left + cell.width;
                    !used.contains(i) && endpoint == at_boundary
                })
                .expect("representative for independent output test");
            let mut forged = batch.clone();
            forged.formulas[index].y += 1;
            let mut wrong_result = case.clone();
            for item in &mut wrong_result.inputs {
                if item.x == claim.x {
                    item.y += 1;
                }
            }
            assert!(MockProver::run(k, &forged, public(&wrong_result))?
                .verify()
                .is_err());
        }
        println!("audit passed");
        return Ok(());
    }
    assert_eq!(action, "bench");
    fs::create_dir(out)?;
    let params =
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&args[4])?, SerdeFormat::Processed)?;
    assert_eq!(params.k(), k);
    let start = Instant::now();
    let vk = keygen_vk(&params, &batch)?;
    let pk = keygen_pk(&params, vk, &batch)?;
    let keygen_seconds = start.elapsed().as_secs_f64();
    pk.get_vk().write(
        &mut fs::File::create(out.join("vk.bin"))?,
        SerdeFormat::Processed,
    )?;
    let instances: Vec<_> = claims.iter().map(Vec::as_slice).collect();
    for label in ["warmup", "formal"] {
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
        let start = Instant::now();
        create_proof::<
            KZGCommitmentScheme<Bn256>,
            ProverSHPLONK<'_, Bn256>,
            Challenge255<G1Affine>,
            _,
            Blake2bWrite<Vec<u8>, G1Affine, Challenge255<G1Affine>>,
            _,
        >(
            &params,
            &pk,
            std::slice::from_ref(&batch),
            &[instances.as_slice()],
            OsRng,
            &mut transcript,
        )?;
        let proof = transcript.finalize();
        let seconds = start.elapsed().as_secs_f64();
        fs::write(out.join(format!("{label}.proof")), &proof)?;
        if label == "formal" {
            let mut cs = ConstraintSystem::default();
            Batch::configure(&mut cs);
            let conversion_checks: usize = batch.conversions.iter().map(Vec::len).sum();
            fs::write(
                out.join("timing.json"),
                serde_json::to_vec_pretty(&json!({
                    "domain_rows":1<<k,"k":k,"range_values":BASE,"range_table_rows":CONVERSION_ROWS,"split":setup().split,"window":setup().window,"direct_output":setup().direct_output,"gelu_lanes":setup().gelu_lanes,"layout":args[5],"conversion_lanes":setup().lanes,
                    "inputs":case.inputs.len(),"public_lanes":setup().public_lanes,
                    "formula_operations":batch.formulas.len(),"formula_rows":setup().formula_rows(batch.formulas.len()),"conversion_rows":batch.conversions.len(),
                    "conversion_checks":conversion_checks,"work_rows":batch.rows(),
                    "duplicate_copy_positions":case.inputs.len()-batch.formulas.len()-conversion_checks,
                    "advice_columns":cs.num_advice_columns(),"lookups":cs.lookups().len(),
                    "fixed_columns":cs.num_fixed_columns(),"degree":cs.degree(),
                    "total_prove_seconds":seconds,"keygen_seconds":keygen_seconds,"prepare_seconds":prepare_seconds,"proof_bytes":proof.len()
                }))?,
            )?;
            println!(
                "{} / {}: {} rows, {} columns, {seconds:.4}s",
                args[5],
                args[6],
                batch.rows(),
                cs.num_advice_columns()
            );
        }
    }
    Ok(())
}
