//! Optimize the exact TH cubic and range lookups for the k=12 benchmark.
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

const BASE: usize = 4096;
const CORE: usize = 16;
const CENTRAL_WIDTH: i64 = 2048;
const TAIL_WIDTH: i64 = 491520;
const DEN: i128 = 32 * (TAIL_WIDTH as i128).pow(3);
const BIAS: i64 = 1 << 20;
const RADICES: [usize; 10] = [BASE, 120, BASE, BASE, BASE, BASE, BASE, BASE, 4, 3375];
const FORMULA_COLUMNS: usize = CORE + RADICES.len();
#[derive(Clone, Copy)]
struct Setup {
    gelu_lanes: usize,
    fixed_formula: bool,
    exact_digit: bool,
    tagged_conversion: bool,
    shared: bool,
    lanes: usize,
    public_lanes: usize,
}
static SETUP: OnceLock<Setup> = OnceLock::new();
fn setup() -> Setup {
    *SETUP.get().unwrap()
}
impl Setup {
    fn formula_end(self) -> usize {
        self.formula_stride() * self.gelu_lanes
    }
    fn x(self, j: usize) -> usize {
        self.formula_end() + j
    }
    fn y(self, j: usize) -> usize {
        self.formula_end() + self.lanes + if self.shared { 0 } else { j }
    }
    fn work_columns(self) -> usize {
        self.y(self.lanes - 1) + 1
    }
    fn formula_stride(self) -> usize {
        if self.fixed_formula {
            10
        } else {
            FORMULA_COLUMNS
        }
    }
    fn input_index(self) -> usize {
        if self.fixed_formula {
            0
        } else {
            10
        }
    }
    fn output_index(self) -> usize {
        self.input_index() + 1
    }
    fn range_rows(self) -> usize {
        BASE / 2
    }
    fn formula_rows(self, n: usize) -> usize {
        n.div_ceil(self.gelu_lanes)
    }
}
// F(v)=F(u) iff v=u or v=4095-u. Pairing those two values halves the
// fixed table height while keeping the original 12-bit membership check.
fn range_key(x: Expression<Fr>, base: usize) -> Expression<Fr> {
    x.clone() * (x - constant((base - 1) as i64))
}
const DIGIT_BASES: [usize; 4] = [BASE, 120, 4, 3375];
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
    fn tuple(&self) -> [i64; 8] {
        let [a, b, c, d] = self.coefficients;
        [
            self.left,
            self.width,
            a,
            b,
            c,
            d,
            self.left_value,
            self.right_value,
        ]
    }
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
        let formulas: Vec<_> = map.representatives.iter().map(|x| unique[x]).collect();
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
            assert!((0..BASE as i64).contains(&(group.hi - group.lo)));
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
                    let (mut lo, mut hi) = (group.lo, group.hi);
                    if settings.tagged_conversion {
                        // Split the exact-output range into consecutive power-of-two subranges.
                        let mut left = group.lo;
                        loop {
                            let end = group.hi - left + 1;
                            let size =
                                1_i64 << ((u64::BITS - 1 - (end as u64).leading_zeros()).min(11));
                            if *x < left + size {
                                lo = left;
                                hi = left + size - 1;
                                break;
                            }
                            left += size;
                        }
                    }
                    Conversion {
                        lo,
                        hi,
                        representative,
                        claim: unique[x],
                    }
                })
                .collect();
            if settings.shared {
                let mut shared = BTreeMap::<(i64, i64), Vec<Conversion>>::new();
                for job in jobs {
                    shared.entry((job.lo, job.hi)).or_default().push(job);
                }
                for group in shared.values() {
                    conversions.extend(group.chunks(settings.lanes).map(<[_]>::to_vec));
                }
            } else {
                across_groups.extend(jobs);
            }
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
            .max(setup().range_rows());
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
fn formula_values(cells: &[Segment], claim: Claim) -> Vec<Fr> {
    let c = &cells[segment(cells, claim.x)];
    if setup().fixed_formula {
        let (_, remainder) = c.value_and_remainder(claim.x);
        let mut values = vec![field(claim.x), field(claim.y)];
        append_digits(&mut values, &RADICES[2..4], i128::from(claim.y + BIAS));
        append_digits(&mut values, &RADICES[4..], remainder);
        return values;
    }
    let t = claim.x - c.left;
    let l = i64::from(t == 0);
    let r = i64::from(t == c.width);
    let (_, remainder) = c.value_and_remainder(claim.x);
    // The final four core positions hold x, y, and endpoint/interior data.
    let mut values = vec![Fr::ZERO; CORE];
    for (v, x) in values[..8].iter_mut().zip(c.tuple()) {
        *v = field(x);
    }
    values[10] = field(claim.x);
    values[11] = field(claim.y);
    values[12] = field(t).invert().unwrap_or(Fr::ZERO);
    values[13] = field(l);
    values[14] = field(r);
    values[15] = field(1 - l - r);
    let radices = RADICES;
    append_digits(&mut values, &radices[..2], i128::from(t - r * c.width));
    append_digits(&mut values, &radices[2..4], i128::from(claim.y + BIAS));
    append_digits(&mut values, &radices[4..], remainder);
    // The quotient is the original claim, checked by the gate.
    values
}

#[derive(Clone, Debug)]
struct Config {
    a: Vec<Column<Advice>>,
    q: Vec<Selector>,
    rep_x: Vec<Column<Fixed>>,
    bound: Vec<[Column<Fixed>; 2]>,
    slot_active: Vec<Selector>,
    table: Option<[TableColumn; 9]>,
    ranges: Vec<TableColumn>,
    tagged: Option<[TableColumn; 2]>,
    formula_fixed: Vec<[Column<Fixed>; 8]>,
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
        let radices = RADICES;
        let table = (!cfg.fixed_formula).then(|| std::array::from_fn(|_| cs.lookup_table_column()));
        let ranges: Vec<_> = (0..if cfg.exact_digit {
            DIGIT_BASES.len()
        } else {
            1
        })
            .map(|_| cs.lookup_table_column())
            .collect();
        let range = ranges[0];
        let tagged = cfg
            .tagged_conversion
            .then(|| std::array::from_fn(|_| cs.lookup_table_column()));
        let formula_fixed: Vec<[Column<Fixed>; 8]> =
            (0..if cfg.fixed_formula { cfg.gelu_lanes } else { 0 })
                .map(|_| std::array::from_fn(|_| cs.fixed_column()))
                .collect();
        let a: Vec<_> = (0..cfg.work_columns())
            .map(|_| cs.advice_column())
            .collect();
        let public: Vec<[Column<Instance>; 2]> = (0..cfg.public_lanes)
            .map(|_| std::array::from_fn(|_| cs.instance_column()))
            .collect();
        for lane in &public {
            for col in lane {
                cs.enable_equality(*col);
            }
        }
        let mut equality = std::collections::BTreeSet::new();
        for j in 0..cfg.gelu_lanes {
            equality.extend([
                j * cfg.formula_stride() + cfg.input_index(),
                j * cfg.formula_stride() + cfg.output_index(),
            ]);
        }
        for lane in 0..cfg.lanes {
            equality.extend([cfg.x(lane), cfg.y(lane)]);
        }
        for idx in equality {
            cs.enable_equality(a[idx]);
        }
        let q: Vec<_> = (0..cfg.gelu_lanes).map(|_| cs.complex_selector()).collect();
        let rep_x: Vec<_> = (0..cfg.gelu_lanes).map(|_| cs.fixed_column()).collect();
        let bound: Vec<[Column<Fixed>; 2]> = (0..if cfg.shared { 1 } else { cfg.lanes })
            .map(|_| std::array::from_fn(|_| cs.fixed_column()))
            .collect();
        let slot_active: Vec<_> = (0..if cfg.shared { 1 } else { cfg.lanes })
            .map(|_| cs.complex_selector())
            .collect();
        for lane in 0..cfg.lanes {
            let b = if cfg.shared { 0 } else { lane };
            if let Some(tag) = tagged {
                cs.lookup("distance in exact tagged interval", |m| {
                    let s = m.query_selector(slot_active[b]);
                    let x = m.query_advice(a[cfg.x(lane)], Rotation::cur());
                    let lo = m.query_fixed(bound[b][0], Rotation::cur());
                    let hi = m.query_fixed(bound[b][1], Rotation::cur());
                    vec![
                        (s.clone() * (hi.clone() - lo.clone() + constant(1)), tag[0]),
                        (s * (x.clone() - lo) * (x - hi), tag[1]),
                    ]
                });
                continue;
            }
            for k in 0..2 {
                cs.lookup("shared conversion range", |m| {
                    let x = m.query_advice(a[cfg.x(lane)], Rotation::cur());
                    let endpoint = m.query_fixed(bound[b][k], Rotation::cur());
                    let distance = if k == 0 { x - endpoint } else { endpoint - x };
                    vec![(
                        m.query_selector(slot_active[b]) * range_key(distance, BASE),
                        range,
                    )]
                });
            }
        }
        for (lane, (&q, &rep_x)) in q.iter().zip(&rep_x).enumerate() {
            let offset = lane * cfg.formula_stride();
            let a = &a[offset..offset + cfg.formula_stride()];
            if cfg.fixed_formula {
                let fixed = formula_fixed[lane];
                for (j, &digit) in a[2..].iter().enumerate() {
                    let radix = RADICES[j + 2];
                    cs.lookup("exact GELU digit", |m| {
                        vec![(
                            m.query_selector(q)
                                * range_key(m.query_advice(digit, Rotation::cur()), radix),
                            ranges[digit_column(radix)],
                        )]
                    });
                }
                cs.create_gate("TH cubic with fixed interval coefficients", |m| {
                    let s = m.query_selector(q);
                    let x = m.query_advice(a[0], Rotation::cur());
                    let y = m.query_advice(a[1], Rotation::cur());
                    let t = x.clone() - m.query_fixed(fixed[0], Rotation::cur());
                    let c: Vec<_> = fixed[1..5]
                        .iter()
                        .map(|&col| m.query_fixed(col, Rotation::cur()))
                        .collect();
                    let den = m.query_fixed(fixed[5], Rotation::cur());
                    let branch = m.query_fixed(fixed[6], Rotation::cur());
                    let endpoint = m.query_fixed(fixed[7], Rotation::cur());
                    let rep = m.query_fixed(rep_x, Rotation::cur());
                    let digits: Vec<_> = a[2..]
                        .iter()
                        .map(|&col| m.query_advice(col, Rotation::cur()))
                        .collect();
                    let digit = |start: usize, end: usize| {
                        (start..end).rev().fold(constant(0), |acc, j| {
                            acc * constant(RADICES[j] as i64) + digits[j - 2].clone()
                        })
                    };
                    let n = ((c[3].clone() * t.clone() + c[2].clone()) * t.clone() + c[1].clone())
                        * t
                        + c[0].clone();
                    vec![
                        s.clone() * (x - rep),
                        s.clone() * (digit(2, 4) - y.clone() - constant(BIAS)),
                        s.clone()
                            * branch.clone()
                            * (n - y.clone() * den - digit(4, RADICES.len())),
                        s * (constant(1) - branch) * (y - endpoint),
                    ]
                });
                continue;
            }
            let table = table.unwrap();
            cs.lookup("fixed TH coefficients and endpoints", |m| {
                let s = m.query_selector(q);
                let mut terms = vec![(s.clone(), table[0])];
                for (&col, &tab) in a[..8].iter().zip(&table[1..]) {
                    terms.push((s.clone() * m.query_advice(col, Rotation::cur()), tab));
                }
                terms
            });
            for (i, &col) in a[CORE..].iter().enumerate() {
                let radix = if cfg.exact_digit { radices[i] } else { BASE };
                cs.lookup("shared formula digit", |m| {
                    vec![(
                        m.query_selector(q)
                            * range_key(m.query_advice(col, Rotation::cur()), radix),
                        ranges[if cfg.exact_digit {
                            digit_column(radix)
                        } else {
                            0
                        }],
                    )]
                });
            }
            for (i, &radix) in radices
                .iter()
                .enumerate()
                .filter(|&(i, r)| i == 0 || (!cfg.exact_digit && *r < BASE))
            {
                cs.lookup("restrict formula digit within the shared table", |m| {
                    let shift = if i == 0 {
                        let width = m.query_advice(a[1], Rotation::cur());
                        let wide = (width - constant(CENTRAL_WIDTH))
                            * Expression::Constant(
                                field(TAIL_WIDTH - CENTRAL_WIDTH).invert().unwrap(),
                            );
                        (constant(1) - wide) * constant(BASE as i64 - CENTRAL_WIDTH)
                    } else {
                        constant((BASE - radix) as i64)
                    };
                    vec![(
                        m.query_selector(q)
                            * range_key(m.query_advice(a[CORE + i], Rotation::cur()) + shift, BASE),
                        range,
                    )]
                });
            }
            cs.create_gate("exact TH integer GELU", |m| {
                let v: Vec<_> = a[..FORMULA_COLUMNS]
                    .iter()
                    .map(|&col| m.query_advice(col, Rotation::cur()))
                    .collect();
                let digit = |start: usize, end: usize| {
                    (start..end).rev().fold(constant(0), |n, i| {
                        n * constant(radices[i] as i64) + v[CORE + i].clone()
                    })
                };
                let w = v[1].clone();
                let t = v[10].clone() - v[0].clone();
                let y = v[11].clone();
                let [l, r, inside] = [v[13].clone(), v[14].clone(), v[15].clone()];
                let wide = (w.clone() - constant(CENTRAL_WIDTH))
                    * Expression::Constant(field(TAIL_WIDTH - CENTRAL_WIDTH).invert().unwrap());
                let central_factor = Expression::Constant(
                    field((DEN / (32 * i128::from(CENTRAL_WIDTH).pow(3))) as i64)
                        .invert()
                        .unwrap(),
                );
                let scale = wide.clone() + (constant(1) - wide.clone()) * central_factor;
                let n = v[2].clone() * w.clone() * w.clone() * w.clone()
                    + v[3].clone() * t.clone() * w.clone() * w.clone()
                    + v[4].clone() * t.clone() * t.clone() * w.clone()
                    + v[5].clone() * t.clone() * t.clone() * t.clone();
                let den = constant(32) * w.clone() * w.clone() * w.clone();
                let s = m.query_selector(q);
                [
                    l.clone() * (l.clone() - constant(1)),
                    r.clone() * (r.clone() - constant(1)),
                    inside.clone() * (inside.clone() - constant(1)),
                    l.clone() + r.clone() + inside.clone() - constant(1),
                    l.clone() * t.clone(),
                    r.clone() * (t.clone() - w.clone()),
                    inside.clone() * (t.clone() * v[12].clone() - constant(1)),
                    digit(0, 2) - t + r.clone() * w,
                    (constant(1) - wide) * v[CORE + 1].clone(),
                    digit(2, 4) - y.clone() - constant(BIAS),
                    inside * (n - y.clone() * den - scale * digit(4, radices.len())),
                    l * (y.clone() - v[6].clone()),
                    r * (y - v[7].clone()),
                ]
                .into_iter()
                .map(|e| s.clone() * e)
                .collect::<Vec<_>>()
            });
            cs.create_gate("representative input bound to fixed range mapping", |m| {
                vec![
                    m.query_selector(q)
                        * (m.query_advice(a[10], Rotation::cur())
                            - m.query_fixed(rep_x, Rotation::cur())),
                ]
            });
        }
        Config {
            a,
            q,
            rep_x,
            bound,
            slot_active,
            table,
            ranges,
            tagged,
            formula_fixed,
            public,
        }
    }
    fn synthesize(&self, c: Config, mut lay: impl Layouter<Fr>) -> Result<(), Error> {
        if let Some(columns) = c.table {
            lay.assign_table(
                || "TH coefficient table",
                |mut table| {
                    for col in columns {
                        table.assign_cell(|| "disabled", col, 0, || Value::known(Fr::ZERO))?;
                    }
                    for (i, seg) in self.cells.iter().enumerate() {
                        for (col, v) in columns
                            .into_iter()
                            .zip(std::iter::once(1).chain(seg.tuple()))
                        {
                            table.assign_cell(
                                || "fixed coefficient",
                                col,
                                i + 1,
                                || Value::known(field(v)),
                            )?;
                        }
                    }
                    Ok(())
                },
            )?;
        }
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
        if let Some([tag, value]) = c.tagged {
            lay.assign_table(
                || "width-tagged paired distance",
                |mut table| {
                    for col in [tag, value] {
                        table.assign_cell(|| "disabled", col, 0, || Value::known(Fr::ZERO))?;
                    }
                    let mut row = 1;
                    for k in 0..=11 {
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
                    assert_eq!(row, 2049);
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
                    let offset = lane * cfg.formula_stride();
                    c.q[lane].enable(&mut reg, row)?;
                    reg.assign_fixed(
                        || "representative input",
                        c.rep_x[lane],
                        row,
                        || Value::known(field(claim.x)),
                    )?;
                    if cfg.fixed_formula {
                        let seg = &self.cells[segment(&self.cells, claim.x)];
                        let w = i128::from(seg.width);
                        let norm = DEN / (32 * w.pow(3));
                        let [a, b, cubic2, d] = seg.coefficients.map(i128::from);
                        let t = claim.x - seg.left;
                        let interior = i128::from(t != 0 && t != seg.width);
                        let endpoint = if t == 0 {
                            seg.left_value
                        } else {
                            seg.right_value
                        };
                        // Keep the cubic evaluation in the gate. Only interval constants and
                        // the denominator scale are loaded as fixed values.
                        let fixed = [
                            i128::from(seg.left),
                            a * w.pow(3) * norm,
                            b * w * w * norm,
                            cubic2 * w * norm,
                            d * norm,
                            DEN,
                            interior,
                            i128::from(endpoint),
                        ];
                        for (&col, n) in c.formula_fixed[lane].iter().zip(fixed) {
                            reg.assign_fixed(
                                || "TH interval constant",
                                col,
                                row,
                                || Value::known(wide_field(n)),
                            )?;
                        }
                    }
                    let mut inputs = None;
                    let mut outputs = None;
                    for (j, (col, v)) in c.a[offset..offset + cfg.formula_stride()]
                        .iter()
                        .zip(formula_values(&self.cells, claim))
                        .enumerate()
                    {
                        let cell =
                            reg.assign_advice(|| "formula", *col, row, || Value::known(v))?;
                        if j == cfg.input_index() {
                            inputs = Some(cell.cell());
                        }
                        if j == cfg.output_index() {
                            outputs = Some(cell.cell());
                        }
                    }
                    formulas.push([inputs.unwrap(), outputs.unwrap()]);
                }
                let mut conversions = Vec::with_capacity(self.conversions.len());
                for (i, jobs) in self.conversions.iter().enumerate() {
                    let row = i;
                    let mut routed: Vec<[AssignedCell; 2]> = Vec::with_capacity(jobs.len());
                    for lane in 0..if cfg.shared { cfg.lanes } else { jobs.len() } {
                        let job = jobs.get(lane).unwrap_or(&jobs[0]);
                        if lane == 0 || !cfg.shared {
                            let b = if cfg.shared { 0 } else { lane };
                            c.slot_active[b].enable(&mut reg, row)?;
                            for (&col, v) in c.bound[b].iter().zip([job.lo, job.hi]) {
                                reg.assign_fixed(
                                    || "range bound",
                                    col,
                                    row,
                                    || Value::known(field(v)),
                                )?;
                            }
                        }
                        let input = reg
                            .assign_advice(
                                || "converted original input",
                                c.a[cfg.x(lane)],
                                row,
                                || Value::known(field(job.claim.x)),
                            )?
                            .cell();
                        let output = if cfg.shared && lane > 0 {
                            routed[0][1]
                        } else {
                            let cell = reg
                                .assign_advice(
                                    || "representative output",
                                    c.a[cfg.y(lane)],
                                    row,
                                    || Value::known(field(self.formulas[job.representative].y)),
                                )?
                                .cell();
                            reg.constrain_equal(cell, formulas[job.representative][1])?;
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
    assert!(["overlay", "overlay-mixed"].contains(&args[5].as_str()));
    let lanes: usize = args[6].parse()?;
    let public_lanes: usize = std::env::var("TH_K12_PUBLIC_LANES")
        .unwrap_or_else(|_| "10".into())
        .parse()?;
    let gelu_lanes: usize = std::env::var("TH_K12_GELU_LANES")
        .unwrap_or_else(|_| "2".into())
        .parse()?;
    assert!(
        (4..=16).contains(&lanes)
            && (10..=16).contains(&public_lanes)
            && (2..=4).contains(&gelu_lanes)
    );
    SETUP
        .set(Setup {
            gelu_lanes,
            fixed_formula: std::env::var("TH_OPT_FIXED").as_deref() == Ok("1"),
            exact_digit: std::env::var("TH_OPT_DIGIT").as_deref() == Ok("1"),
            tagged_conversion: std::env::var("TH_OPT_TAGGED").as_deref() == Ok("1"),
            shared: args[5] == "overlay",
            lanes,
            public_lanes,
        })
        .ok()
        .unwrap();
    assert!(!setup().fixed_formula || setup().exact_digit);
    assert_eq!(
        RADICES[4..].iter().map(|&b| b as i128).product::<i128>(),
        DEN
    );
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    assert!(case.inputs.iter().all(|r| r.kind == 1));
    let claims = public(&case);
    let k = 12;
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
                    "domain_rows":1<<k,"k":k,"range_values":BASE,"range_table_rows":setup().range_rows().max(if setup().tagged_conversion{2049}else{0}),"fixed_formula":setup().fixed_formula,"exact_digit":setup().exact_digit,"tagged_conversion":setup().tagged_conversion,"gelu_lanes":setup().gelu_lanes,"layout":args[5],"conversion_lanes":setup().lanes,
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
