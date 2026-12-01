//! Compare two integer range tables with the same public GELU claims.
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

const LANES: usize = 8;
const PUBLIC_LANES: usize = 4;
const CORE: usize = 16;
const CENTRAL_WIDTH: i64 = 2048;
const TAIL_WIDTH: i64 = 491520;
const DEN: i128 = 32 * (TAIL_WIDTH as i128).pow(3);
const BIAS: i64 = 1 << 20;
static SETUP: OnceLock<(usize, bool)> = OnceLock::new();

fn settings() -> (usize, bool) {
    *SETUP.get().unwrap()
}
fn bases() -> Vec<usize> {
    let (base, _) = settings();
    let mut all = vec![base, TAIL_WIDTH as usize / base, base, base];
    all.extend(if base == 4096 {
        vec![base, base, base, base, 4, 3375]
    } else {
        vec![base, base, base, 8000, 864]
    });
    all
}
fn work_columns() -> usize {
    CORE + if settings().1 {
        2 * LANES
    } else {
        bases().len()
    }
}
fn field(x: i64) -> Fr {
    if x < 0 {
        -Fr::from(x.unsigned_abs())
    } else {
        Fr::from(x as u64)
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
#[derive(Clone)]
struct Conversion {
    lo: i64,
    hi: i64,
    representative: usize,
    claims: Vec<Claim>,
}
#[derive(Clone)]
struct Batch {
    cells: Vec<Segment>,
    formulas: Vec<Claim>,
    conversions: Vec<Conversion>,
    bindings: Vec<(usize, usize)>,
}

fn segment(cells: &[Segment], x: i64) -> usize {
    let i = cells.partition_point(|c| c.left + c.width < x);
    assert!(i < cells.len() && cells[i].left <= x);
    i
}
impl Batch {
    fn new(case: &Case, mapping: Option<Mapping>) -> Self {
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
        assert_eq!(case.inputs.len(), 36864);
        assert!(case.inputs.iter().all(|r| r.kind == 1));
        if let Some(map) = mapping {
            let (base, _) = settings();
            let unique: BTreeMap<_, _> = case.inputs.iter().map(|r| (r.x, *r)).collect();
            assert!(case.inputs.iter().all(|r| unique[&r.x].y == r.y));
            let formulas: Vec<_> = map.representatives.iter().map(|x| unique[x]).collect();
            let representatives: BTreeMap<_, _> =
                formulas.iter().enumerate().map(|(i, r)| (r.x, i)).collect();
            let mut route: BTreeMap<_, _> =
                representatives.iter().map(|(&x, &i)| (x, (i, 0))).collect();
            assert_eq!(route.len(), 6376);
            let mut conversions = vec![];
            for g in map.groups {
                let representative = representatives[&g.representative];
                let cell = segment(&case.cells, g.representative);
                assert_eq!(cell, segment(&case.cells, g.lo));
                assert_eq!(cell, segment(&case.cells, g.hi));
                assert!((0..base as i64).contains(&(g.hi - g.lo)));
                let y = formulas[representative].y;
                for x in g.lo..=g.hi {
                    assert_eq!(case.cells[cell].value_and_remainder(x).0, y);
                }
                for chunk in g.inputs.chunks(LANES) {
                    let row = formulas.len() + conversions.len();
                    let claims: Vec<_> = chunk
                        .iter()
                        .enumerate()
                        .map(|(lane, x)| {
                            assert!((g.lo..=g.hi).contains(x));
                            assert_eq!(unique[x].y, y);
                            assert!(route.insert(*x, (row, lane)).is_none());
                            unique[x]
                        })
                        .collect();
                    conversions.push(Conversion {
                        lo: g.lo,
                        hi: g.hi,
                        representative,
                        claims,
                    });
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
        } else {
            Self {
                cells: case.cells.clone(),
                formulas: case.inputs.clone(),
                conversions: vec![],
                bindings: (0..case.inputs.len()).map(|i| (i, 0)).collect(),
            }
        }
    }
    fn rows(&self) -> usize {
        self.formulas.len() + self.conversions.len()
    }
    fn k(&self) -> u32 {
        let height = self
            .rows()
            .max(self.bindings.len().div_ceil(PUBLIC_LANES))
            .max(settings().0);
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
    let radices = bases();
    append_digits(&mut values, &radices[..2], i128::from(t - r * c.width));
    append_digits(&mut values, &radices[2..4], i128::from(claim.y + BIAS));
    append_digits(&mut values, &radices[4..], remainder);
    // The quotient is the original claim, checked by the gate.
    values.resize(work_columns(), Fr::ZERO);
    values
}

#[derive(Clone, Debug)]
struct Config {
    a: Vec<Column<Advice>>,
    q: Selector,
    q_rep: Option<Selector>,
    q_conv: Option<Selector>,
    rep_x: Option<Column<Fixed>>,
    low: Option<Column<Fixed>>,
    high: Option<Column<Fixed>>,
    table: [TableColumn; 9],
    range: TableColumn,
    public: [[Column<Instance>; 2]; PUBLIC_LANES],
}
impl Circuit<Fr> for Batch {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        self.clone()
    }
    fn configure(cs: &mut ConstraintSystem<Fr>) -> Config {
        let (base, mixed) = settings();
        let radices = bases();
        let table = std::array::from_fn(|_| cs.lookup_table_column());
        let range = cs.lookup_table_column();
        let a: Vec<_> = (0..work_columns()).map(|_| cs.advice_column()).collect();
        let public = std::array::from_fn(|_| std::array::from_fn(|_| cs.instance_column()));
        for lane in &public {
            for column in lane {
                cs.enable_equality(*column);
            }
        }
        for &i in &[10, 11] {
            cs.enable_equality(a[i]);
        }
        if mixed {
            for col in &a[..LANES] {
                cs.enable_equality(*col);
            }
        }
        let q = cs.complex_selector();
        let q_conv = mixed.then(|| cs.complex_selector());
        let q_rep = mixed.then(|| cs.complex_selector());
        let rep_x = mixed.then(|| cs.fixed_column());
        let low = mixed.then(|| cs.fixed_column());
        let high = mixed.then(|| cs.fixed_column());
        cs.lookup("fixed TH coefficients and endpoints", |m| {
            let s = m.query_selector(q);
            let mut terms = vec![(s.clone(), table[0])];
            for (&col, &tab) in a[..8].iter().zip(&table[1..]) {
                terms.push((s.clone() * m.query_advice(col, Rotation::cur()), tab));
            }
            terms
        });
        for (i, &col) in a[CORE..].iter().enumerate() {
            cs.lookup("shared full integer range", |m| {
                let mut active = constant(0);
                if i < radices.len() {
                    active = active + m.query_selector(q);
                }
                if let Some(conv) = q_conv {
                    active = active + m.query_selector(conv);
                }
                vec![(active * m.query_advice(col, Rotation::cur()), range)]
            });
            if i < radices.len() && (radices[i] < base || i == 0) {
                cs.lookup("restrict formula radix within the shared table", |m| {
                    let shift = if i == 0 {
                        let w = m.query_advice(a[1], Rotation::cur());
                        let wide = (w - constant(CENTRAL_WIDTH))
                            * Expression::Constant(
                                field(TAIL_WIDTH - CENTRAL_WIDTH).invert().unwrap(),
                            );
                        (constant(1) - wide) * constant(base as i64 - CENTRAL_WIDTH)
                    } else {
                        constant((base - radices[i]) as i64)
                    };
                    vec![(
                        m.query_selector(q) * (m.query_advice(col, Rotation::cur()) + shift),
                        range,
                    )]
                });
            }
        }
        cs.create_gate("exact TH integer GELU", |m| {
            let v: Vec<_> = a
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
        if let (Some(rep), Some(conv), Some(fixed_x), Some(lo), Some(hi)) =
            (q_rep, q_conv, rep_x, low, high)
        {
            cs.create_gate("representative input bound to fixed range mapping", |m| {
                vec![
                    m.query_selector(rep)
                        * (m.query_advice(a[10], Rotation::cur())
                            - m.query_fixed(fixed_x, Rotation::cur())),
                ]
            });
            cs.create_gate("eight original inputs checked against shared bounds", |m| {
                let s = m.query_selector(conv);
                let lower = m.query_fixed(lo, Rotation::cur());
                let upper = m.query_fixed(hi, Rotation::cur());
                let mut checks = Vec::with_capacity(2 * LANES);
                for j in 0..LANES {
                    let x = m.query_advice(a[j], Rotation::cur());
                    let d_lo = m.query_advice(a[CORE + 2 * j], Rotation::cur());
                    let d_hi = m.query_advice(a[CORE + 2 * j + 1], Rotation::cur());
                    checks.push(s.clone() * (x.clone() - lower.clone() - d_lo));
                    checks.push(s.clone() * (upper.clone() - x - d_hi));
                }
                checks
            });
        }
        Config {
            a,
            q,
            q_rep,
            q_conv,
            rep_x,
            low,
            high,
            table,
            range,
            public,
        }
    }
    fn synthesize(&self, c: Config, mut lay: impl Layouter<Fr>) -> Result<(), Error> {
        lay.assign_table(
            || "TH coefficient table",
            |mut table| {
                for col in c.table {
                    table.assign_cell(|| "disabled", col, 0, || Value::known(Fr::ZERO))?;
                }
                for (i, seg) in self.cells.iter().enumerate() {
                    for (col, v) in c
                        .table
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
        lay.assign_table(
            || "shared contiguous integer range",
            |mut table| {
                for n in 0..settings().0 {
                    table.assign_cell(
                        || "allowed integer",
                        c.range,
                        n,
                        || Value::known(Fr::from(n as u64)),
                    )?;
                }
                Ok(())
            },
        )?;
        let routed = lay.assign_region(
            || "GELU and packed representative conversions",
            |mut reg| {
                let mut rows: Vec<(Vec<AssignedCell>, AssignedCell)> =
                    Vec::with_capacity(self.rows());
                for (i, &claim) in self.formulas.iter().enumerate() {
                    c.q.enable(&mut reg, i)?;
                    if let (Some(selector), Some(fixed_x)) = (c.q_rep, c.rep_x) {
                        selector.enable(&mut reg, i)?;
                        reg.assign_fixed(
                            || "representative input",
                            fixed_x,
                            i,
                            || Value::known(field(claim.x)),
                        )?;
                    }
                    let mut input = None;
                    let mut output = None;
                    for (j, (col, v)) in
                        c.a.iter()
                            .zip(formula_values(&self.cells, claim))
                            .enumerate()
                    {
                        let cell = reg.assign_advice(|| "formula", *col, i, || Value::known(v))?;
                        if j == 10 {
                            input = Some(cell.cell());
                        }
                        if j == 11 {
                            output = Some(cell.cell());
                        }
                    }
                    rows.push((vec![input.unwrap()], output.unwrap()));
                }
                for (i, conversion) in self.conversions.iter().enumerate() {
                    let row = self.formulas.len() + i;
                    c.q_conv.unwrap().enable(&mut reg, row)?;
                    reg.assign_fixed(
                        || "verified interval lower bound",
                        c.low.unwrap(),
                        row,
                        || Value::known(field(conversion.lo)),
                    )?;
                    reg.assign_fixed(
                        || "verified interval upper bound",
                        c.high.unwrap(),
                        row,
                        || Value::known(field(conversion.hi)),
                    )?;
                    let mut inputs = Vec::with_capacity(LANES);
                    for j in 0..LANES {
                        let x = conversion.claims.get(j).map_or(conversion.lo, |c| c.x);
                        let input = reg.assign_advice(
                            || "original unique input",
                            c.a[j],
                            row,
                            || Value::known(field(x)),
                        )?;
                        inputs.push(input.cell());
                        for (col, delta) in [
                            (CORE + 2 * j, x - conversion.lo),
                            (CORE + 2 * j + 1, conversion.hi - x),
                        ] {
                            reg.assign_advice(
                                || "bounded distance",
                                c.a[col],
                                row,
                                || Value::known(field(delta)),
                            )?;
                        }
                    }
                    let y = self.formulas[conversion.representative].y;
                    let output = reg.assign_advice(
                        || "shared GELU output",
                        c.a[11],
                        row,
                        || Value::known(field(y)),
                    )?;
                    reg.constrain_equal(output.cell(), rows[conversion.representative].1)?;
                    rows.push((inputs, output.cell()));
                }
                Ok(rows)
            },
        )?;
        for (i, &(row, lane)) in self.bindings.iter().enumerate() {
            let [x, y] = c.public[i % PUBLIC_LANES];
            let position = i / PUBLIC_LANES;
            lay.constrain_instance(routed[row].0[lane], x, position)?;
            lay.constrain_instance(routed[row].1, y, position)?;
        }
        Ok(())
    }
}

fn public(case: &Case) -> Vec<Vec<Fr>> {
    let mut columns = vec![vec![]; 2 * PUBLIC_LANES];
    for (i, claim) in case.inputs.iter().enumerate() {
        let lane = i % PUBLIC_LANES;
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
        "ACTION CASE NEW_OUT PARAM_FILE TABLE_ROWS direct|mixed MAPPING"
    );
    let (action, out) = (&args[1], Path::new(&args[3]));
    let base: usize = args[5].parse()?;
    assert!([4096, 8192].contains(&base));
    assert!(["direct", "mixed"].contains(&args[6].as_str()));
    let mixed = args[6] == "mixed";
    SETUP.set((base, mixed)).unwrap();
    assert_eq!(
        bases()[4..].iter().map(|&b| b as i128).product::<i128>(),
        DEN
    );
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    assert!(case.inputs.iter().all(|r| r.kind == 1));
    let claims = public(&case);
    let k = if mixed { 14 } else { 16 };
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
        let first_converted = if mixed {
            // The independent verifier only uses the supplied public values for
            // verification. The mapping here just selects a test position.
            let map: Mapping = serde_json::from_slice(&fs::read(&args[7])?)?;
            case.inputs
                .iter()
                .position(|r| r.x == map.groups[0].inputs[0])
                .unwrap()
        } else {
            0
        };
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
                bad[2 * (i % PUBLIC_LANES) + j][i / PUBLIC_LANES] += Fr::ONE;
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
    let mapping = if mixed {
        Some(serde_json::from_slice(&fs::read(&args[7])?)?)
    } else {
        None
    };
    let batch = Batch::new(&case, mapping);
    let prepare_seconds = start.elapsed().as_secs_f64();
    assert_eq!(batch.k(), k);
    if action == "audit" {
        MockProver::run(k, &batch, claims.clone())?.assert_satisfied();
        let mut wrong = claims;
        wrong[0][0] += Fr::ONE;
        assert!(MockProver::run(k, &batch, wrong)?.verify().is_err());
        if mixed {
            let mut bad = batch.clone();
            bad.conversions[0].claims[0].x = bad.conversions[0].hi + 1;
            let mut altered = case.clone();
            let old_x = batch.conversions[0].claims[0].x;
            for claim in &mut altered.inputs {
                if claim.x == old_x {
                    claim.x = bad.conversions[0].claims[0].x;
                }
            }
            assert!(MockProver::run(k, &bad, public(&altered))?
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
            let conversion_checks: usize = batch.conversions.iter().map(|r| r.claims.len()).sum();
            fs::write(
                out.join("timing.json"),
                serde_json::to_vec_pretty(&json!({
                    "domain_rows":1<<k,"k":k,"range_table_rows":base,"mode":args[6],
                    "inputs":case.inputs.len(),"public_lanes":PUBLIC_LANES,
                    "formula_rows":batch.formulas.len(),"conversion_rows":batch.conversions.len(),
                    "conversion_checks":conversion_checks,"work_rows":batch.rows(),
                    "duplicate_copy_positions":case.inputs.len()-batch.formulas.len()-conversion_checks,
                    "advice_columns":cs.num_advice_columns(),"lookups":cs.lookups().len(),
                    "fixed_columns":cs.num_fixed_columns(),"degree":cs.degree(),
                    "total_prove_seconds":seconds,"keygen_seconds":keygen_seconds,"prepare_seconds":prepare_seconds,"proof_bytes":proof.len()
                }))?,
            )?;
            println!(
                "{base} {}: {} rows, {} columns, {seconds:.4}s",
                args[6],
                batch.rows(),
                cs.num_advice_columns()
            );
        }
    }
    Ok(())
}
