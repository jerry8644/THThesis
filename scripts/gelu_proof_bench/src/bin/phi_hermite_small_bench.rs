//! Direct cubic Hermite GELU versus cubic Hermite Phi times x, four inputs/proof.
//! PH uses Z=P then X*Z=Y*S^4+R to retain degree5 and one final floor.
use ff::Field;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{
        create_proof, keygen_pk, keygen_vk, verify_proof, Advice, Circuit, Column,
        ConstraintSystem, Error, Expression, Instance, Selector, TableColumn,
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
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::ToPrimitive;
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

const S: i64 = 1 << 24;
const C: i64 = 1 << 40;
const BIAS: i64 = 1 << 47;
fn denominator<const FACTORED: bool>() -> u128 {
    1u128 << denominator_bits::<FACTORED>()
}
fn denominator_bits<const FACTORED: bool>() -> u64 {
    if FACTORED {
        96
    } else {
        72
    }
}
fn remainder_digits<const FACTORED: bool>() -> usize {
    if FACTORED {
        48
    } else {
        36
    }
}
fn local_digits<const CELLS: usize>() -> usize {
    14
}
fn output_column<const FACTORED: bool>() -> usize {
    6
}
fn minimum_k<const CELLS: usize, const FACTORED: bool>() -> u32 {
    let mut cs = ConstraintSystem::<Fr>::default();
    Uniform::<CELLS, FACTORED>::configure(&mut cs);
    let occupied = (CELLS + 1).max(BATCH).max(4);
    (occupied + cs.blinding_factors() + 1)
        .next_power_of_two()
        .trailing_zeros()
}
const BATCH: usize = 4;
type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
fn f(v: i64) -> Fr {
    if v < 0 {
        -Fr::from(v.unsigned_abs())
    } else {
        Fr::from(v as u64)
    }
}
fn p2(n: u64) -> Fr {
    Fr::from(2).pow_vartime([n])
}
fn c(v: i64) -> Expression<Fr> {
    Expression::Constant(f(v))
}
fn save(p: impl AsRef<Path>, v: &serde_json::Value) -> AnyResult<()> {
    fs::write(p, serde_json::to_vec_pretty(v)?)?;
    Ok(())
}
#[derive(Clone, Deserialize)]
struct Case {
    id: String,
    input_scale: i64,
    coefficient_scale: i64,
    normalized_width_units: i64,
    coefficients: Vec<Vec<i64>>,
    inputs: Vec<i64>,
    expected_outputs: Vec<i64>,
    boundary_inputs: Vec<i64>,
    boundary_outputs: Vec<i64>,
}
// Scalars X,index,c0,c1,c2,c3,Y,endpoint,[Z for PH]. Digits local,Y+bias,remainder,gap,X+4S.
#[derive(Clone, Debug)]
struct Row {
    scalars: Vec<Fr>,
    digits: Vec<Vec<Fr>>,
    y: i64,
}
fn digits(v: u128, n: usize) -> Vec<Fr> {
    assert!(v < (1u128 << (2 * n)));
    (0..n)
        .map(|i| Fr::from(((v >> (2 * i)) & 3) as u64))
        .collect()
}
fn table<const CELLS: usize, const FACTORED: bool>(a: &Case) -> Vec<Vec<i64>> {
    let mut t = vec![vec![0; 6]];
    for (j, co) in a.coefficients.iter().enumerate() {
        let mut r = vec![1, j as i64 + 1];
        r.extend(co);
        t.push(r);
    }
    t
}
fn polynomial(a: &Case, j: usize, t: i64) -> BigInt {
    a.coefficients[j]
        .iter()
        .enumerate()
        .fold(BigInt::from(0), |n, (i, co)| {
            n + BigInt::from(*co)
                * BigInt::from(t).pow(i as u32)
                * BigInt::from(S).pow(3 - i as u32)
        })
}
fn field_big(v: &BigInt) -> Fr {
    let (sign, bytes) = v.to_bytes_le();
    let value = bytes
        .iter()
        .rev()
        .fold(Fr::ZERO, |a, b| a * Fr::from(256) + Fr::from(*b as u64));
    if sign == num_bigint::Sign::Minus {
        -value
    } else {
        value
    }
}
fn evaluate<const FACTORED: bool>(a: &Case, j: usize, t: i64, x: i64) -> (i64, u128) {
    let p = polynomial(a, j, t);
    let n = if FACTORED { BigInt::from(x) * p } else { p };
    let (y, r) = n.div_mod_floor(&BigInt::from(denominator::<FACTORED>()));
    (y.to_i64().unwrap(), r.to_u128().unwrap())
}
fn make_row<const CELLS: usize, const FACTORED: bool>(a: &Case, x: i64) -> Row {
    assert!((-4 * S..=2 * S).contains(&x));
    let w = 6 * S;
    let j = (((x + 4 * S) * CELLS as i64 / w) as usize).min(CELLS - 1);
    let t = (x + 4 * S) * CELLS as i64 - j as i64 * w;
    let ep = i64::from(t == w);
    let low = t - ep * w;
    let (y, r) = evaluate::<FACTORED>(a, j, t, x);
    assert!((-BIAS..BIAS).contains(&y));
    let mut ss = vec![f(x), f(j as i64 + 1)];
    ss.extend(a.coefficients[j].iter().map(|v| f(*v)));
    ss.extend([f(y), f(ep)]);
    if FACTORED {
        ss.push(field_big(&polynomial(a, j, t)));
    }
    Row {
        scalars: ss,
        digits: vec![
            digits(low as u128, local_digits::<CELLS>()),
            digits((y + BIAS) as u128, 24),
            digits(r, remainder_digits::<FACTORED>()),
            digits((w - 1 - low) as u128, local_digits::<CELLS>()),
            digits((x + 4 * S) as u128, local_digits::<CELLS>()),
        ],
        y,
    }
}
#[derive(Clone, Debug)]
struct Config {
    q: Selector,
    scalars: Vec<Column<Advice>>,
    digits: Vec<Vec<Column<Advice>>>,
    tuple: Vec<TableColumn>,
    digit: TableColumn,
    short: TableColumn,
    px: Column<Instance>,
    py: Column<Instance>,
}
#[derive(Clone, Debug)]
struct Uniform<const CELLS: usize, const FACTORED: bool> {
    table: Vec<Vec<i64>>,
    rows: Vec<Option<Row>>,
}
impl<const CELLS: usize, const FACTORED: bool> Circuit<Fr> for Uniform<CELLS, FACTORED> {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        Self {
            table: self.table.clone(),
            rows: vec![None; BATCH],
        }
    }
    fn configure(m: &mut ConstraintSystem<Fr>) -> Config {
        assert!(CELLS > 0);
        let q = m.complex_selector();
        let scalars: Vec<_> = (0..output_column::<FACTORED>() + 2 + usize::from(FACTORED))
            .map(|_| m.advice_column())
            .collect();
        let digits: Vec<Vec<_>> = [
            local_digits::<CELLS>(),
            24,
            remainder_digits::<FACTORED>(),
            local_digits::<CELLS>(),
            local_digits::<CELLS>(),
        ]
        .iter()
        .map(|n| (0..*n).map(|_| m.advice_column()).collect())
        .collect();
        let tuple: Vec<_> = (0..output_column::<FACTORED>())
            .map(|_| m.lookup_table_column())
            .collect();
        let digit = m.lookup_table_column();
        let short = m.lookup_table_column();
        let px = m.instance_column();
        let py = m.instance_column();
        for col in [scalars[0], scalars[output_column::<FACTORED>()]] {
            m.enable_equality(col);
        }
        for col in [px, py] {
            m.enable_equality(col);
        }
        m.lookup("complete Uniform coefficient row", |m| {
            let q = m.query_selector(q);
            let mut v = vec![(q.clone(), tuple[0])];
            for i in 1..output_column::<FACTORED>() {
                v.push((
                    q.clone() * m.query_advice(scalars[i], Rotation::cur()),
                    tuple[i],
                ));
            }
            v
        });
        for (g, cols) in digits.iter().enumerate() {
            for (i, col) in cols.iter().enumerate() {
                let tab = if [0, 3, 4].contains(&g) && i == local_digits::<CELLS>() - 1 {
                    short
                } else {
                    digit
                };
                m.lookup("bounded base-4 digit", |m| {
                    vec![(
                        m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                        tab,
                    )]
                });
            }
        }
        m.create_gate("exact Uniform integer formula and bounds", |m| {
            let q = m.query_selector(q);
            let s: Vec<_> = scalars
                .iter()
                .map(|col| m.query_advice(*col, Rotation::cur()))
                .collect();
            let ds: Vec<_> = digits
                .iter()
                .map(|cols| {
                    cols.iter().enumerate().fold(c(0), |v, (i, col)| {
                        v + m.query_advice(*col, Rotation::cur())
                            * Expression::Constant(p2((2 * i) as u64))
                    })
                })
                .collect();
            let w = 6 * S;
            let e = s[output_column::<FACTORED>() + 1].clone();
            let t = ds[0].clone() + e.clone() * c(w);
            let mut polynomial = s[5].clone();
            for i in (0..3).rev() {
                polynomial = polynomial * t.clone()
                    + s[i + 2].clone() * Expression::Constant(p2(24 * (3 - i) as u64));
            }
            let n = if FACTORED {
                s[0].clone() * s[8].clone()
            } else {
                polynomial.clone()
            };
            let mut gates = vec![
                (s[0].clone() + c(4 * S)) * c(CELLS as i64) - (s[1].clone() - c(1)) * c(w) - t,
                ds[0].clone() + ds[3].clone() - c(w - 1),
                ds[4].clone() - s[0].clone() - c(4 * S),
                e.clone() * (e.clone() - c(1)),
                e.clone() * ds[0].clone(),
                e * (s[1].clone() - c(CELLS as i64)),
                ds[1].clone() - s[output_column::<FACTORED>()].clone() - c(BIAS),
                n - s[output_column::<FACTORED>()].clone()
                    * Expression::Constant(p2(denominator_bits::<FACTORED>()))
                    - ds[2].clone(),
            ];
            if FACTORED {
                gates.push(s[8].clone() - polynomial);
            }
            gates.into_iter().map(|g| q.clone() * g).collect::<Vec<_>>()
        });
        Config {
            q,
            scalars,
            digits,
            tuple,
            digit,
            short,
            px,
            py,
        }
    }
    fn synthesize(&self, c: Config, mut l: impl Layouter<Fr>) -> Result<(), Error> {
        assert_eq!(self.rows.len(), BATCH);
        l.assign_table(
            || "Uniform coefficients",
            |mut t| {
                for (j, r) in self.table.iter().enumerate() {
                    for (col, v) in c.tuple.iter().zip(r) {
                        t.assign_cell(|| "tuple", *col, j, || Value::known(f(*v)))?;
                    }
                }
                Ok(())
            },
        )?;
        for (col, n) in [(c.digit, 4), (c.short, 2)] {
            l.assign_table(
                || "small integer range",
                |mut t| {
                    for i in 0..n {
                        t.assign_cell(|| "digit", col, i, || Value::known(f(i as i64)))?;
                    }
                    Ok(())
                },
            )?;
        }
        let cells = l.assign_region(
            || "four Uniform operations",
            |mut region| {
                let mut pairs = vec![];
                for (i, row) in self.rows.iter().enumerate() {
                    c.q.enable(&mut region, i)?;
                    let mut cells = vec![];
                    for (j, col) in c.scalars.iter().enumerate() {
                        cells.push(
                            region
                                .assign_advice(
                                    || "scalar",
                                    *col,
                                    i,
                                    || {
                                        row.as_ref()
                                            .map(|r| Value::known(r.scalars[j]))
                                            .unwrap_or(Value::unknown())
                                    },
                                )?
                                .cell(),
                        );
                    }
                    for (g, cols) in c.digits.iter().enumerate() {
                        for (j, col) in cols.iter().enumerate() {
                            region.assign_advice(
                                || "range digit",
                                *col,
                                i,
                                || {
                                    row.as_ref()
                                        .map(|r| Value::known(r.digits[g][j]))
                                        .unwrap_or(Value::unknown())
                                },
                            )?;
                        }
                    }
                    pairs.push((cells[0], cells[output_column::<FACTORED>()]));
                }
                Ok(pairs)
            },
        )?;
        for (i, (x, y)) in cells.iter().enumerate() {
            l.constrain_instance(*x, c.px, i)?;
            l.constrain_instance(*y, c.py, i)?;
        }
        Ok(())
    }
}
fn circuit<const CELLS: usize, const FACTORED: bool>(
    a: &Case,
    xs: &[i64],
) -> Uniform<CELLS, FACTORED> {
    assert_eq!(xs.len(), BATCH);
    Uniform {
        table: table::<CELLS, FACTORED>(a),
        rows: xs
            .iter()
            .map(|x| Some(make_row::<CELLS, FACTORED>(a, *x)))
            .collect(),
    }
}
fn public<const CELLS: usize, const FACTORED: bool>(s: &Uniform<CELLS, FACTORED>) -> Vec<Vec<Fr>> {
    vec![
        s.rows
            .iter()
            .map(|r| r.as_ref().unwrap().scalars[0])
            .collect(),
        s.rows
            .iter()
            .map(|r| r.as_ref().unwrap().scalars[output_column::<FACTORED>()])
            .collect(),
    ]
}
fn reject<const CELLS: usize, const FACTORED: bool>(
    k: u32,
    s: &Uniform<CELLS, FACTORED>,
    label: &str,
) {
    assert!(
        MockProver::run(k, s, public(s)).unwrap().verify().is_err(),
        "attack accepted: {label}"
    );
}
fn checks<const CELLS: usize, const FACTORED: bool>(a: &Case, out: &Path) -> AnyResult<()> {
    let w = 6 * S;
    let k = minimum_k::<CELLS, FACTORED>();
    assert_eq!(a.normalized_width_units, w);
    assert_eq!(a.input_scale, S);
    assert_eq!(a.coefficient_scale, C);
    assert_eq!(a.coefficients.len(), CELLS);
    assert!(a.coefficients.iter().all(|r| r.len() == 4));
    assert_eq!(a.inputs.len(), 16384);
    assert_eq!(a.expected_outputs.len(), 16384);
    let mut cs = ConstraintSystem::<Fr>::default();
    Uniform::<CELLS, FACTORED>::configure(&mut cs);
    let advice = output_column::<FACTORED>()
        + 2
        + usize::from(FACTORED)
        + 3 * local_digits::<CELLS>()
        + 24
        + remainder_digits::<FACTORED>();
    assert_eq!(cs.num_advice_columns(), advice);
    let lookups = 1 + 3 * local_digits::<CELLS>() + 24 + remainder_digits::<FACTORED>();
    assert_eq!(cs.lookups().len(), lookups);
    assert_eq!(cs.degree(), 5);
    assert_eq!(cs.num_fixed_columns(), output_column::<FACTORED>() + 2);
    for (x, y) in a.inputs.iter().zip(&a.expected_outputs) {
        assert_eq!(make_row::<CELLS, FACTORED>(a, *x).y, *y);
    }
    assert_eq!(a.boundary_inputs.len(), a.boundary_outputs.len());
    for (x, y) in a.boundary_inputs.iter().zip(&a.boundary_outputs) {
        assert_eq!(make_row::<CELLS, FACTORED>(a, *x).y, *y);
    }
    let mut expected_boundaries = vec![];
    for j in 0..=CELLS {
        let numerator = j as i64 * w;
        let floor = -4 * S + numerator / CELLS as i64;
        let ceil = -4 * S + (numerator + CELLS as i64 - 1) / CELLS as i64;
        for x0 in [floor, ceil] {
            for delta in [-1, 0, 1] {
                let x = x0 + delta;
                if (-4 * S..=2 * S).contains(&x) {
                    expected_boundaries.push(x);
                }
            }
        }
    }
    expected_boundaries.sort_unstable();
    expected_boundaries.dedup();
    assert_eq!(a.boundary_inputs, expected_boundaries);
    // Every stored boundary has its integer formula checked above. Circuit
    // checks cover domain ends, zero and 17 distributed boundaries; every Mock
    // includes the complete coefficient table.
    let mut circuit_boundaries = vec![-4 * S, -4 * S + 1, -1, 0, 1, 2 * S - 1, 2 * S];
    for i in 0..=16 {
        let j = i * CELLS / 16;
        let numerator = j as i64 * w;
        for x0 in [
            -4 * S + numerator / CELLS as i64,
            -4 * S + (numerator + CELLS as i64 - 1) / CELLS as i64,
        ] {
            for delta in [-1, 0, 1] {
                let x = x0 + delta;
                if (-4 * S..=2 * S).contains(&x) {
                    circuit_boundaries.push(x);
                }
            }
        }
    }
    circuit_boundaries.sort_unstable();
    circuit_boundaries.dedup();
    for xs in circuit_boundaries.chunks(BATCH) {
        let mut block = xs.to_vec();
        block.resize(BATCH, xs[0]);
        let s = circuit::<CELLS, FACTORED>(a, &block);
        MockProver::run(k, &s, public(&s))?.assert_satisfied();
    }
    let base = circuit::<CELLS, FACTORED>(a, &a.inputs[..BATCH]);
    let table_rows = table::<CELLS, FACTORED>(a).len();
    let reserved = cs.blinding_factors() + 1;
    assert!(table_rows > BATCH && table_rows > 4);
    assert!(table_rows <= (1 << k) - reserved && table_rows > (1 << (k - 1)) - reserved);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let lower = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        MockProver::run(k - 1, &base, vec![vec![], vec![]])
    }));
    std::panic::set_hook(hook);
    assert!(match lower {
        Err(_) => true,
        Ok(r) => r.is_err(),
    });
    for idx in 0..output_column::<FACTORED>() + 2 + usize::from(FACTORED) {
        let mut bad = base.clone();
        bad.rows[0].as_mut().unwrap().scalars[idx] += f(1);
        reject(k, &bad, "changed scalar / coefficient / endpoint");
    }
    if FACTORED {
        // At X=0 the final product is independent of Z. Only Z=P can reject this.
        let mut bad = circuit::<CELLS, FACTORED>(a, &vec![0; BATCH]);
        bad.rows[0].as_mut().unwrap().scalars[8] += Fr::ONE;
        reject(k, &bad, "Z binding at zero input");
    }
    for g in 0..5 {
        let mut bad = base.clone();
        bad.rows[0].as_mut().unwrap().digits[g][0] += f(1);
        reject(k, &bad, "inconsistent range decomposition");
    }
    for forged in [f(4), f(2).invert().unwrap()] {
        let mut bad = base.clone();
        let ds = &mut bad.rows[0].as_mut().unwrap().digits[1];
        let delta = forged - ds[0];
        ds[0] = forged;
        ds[1] -= delta * f(4).invert().unwrap();
        reject(k, &bad, "invalid digit with unchanged represented integer");
    }
    let mut bad = circuit::<CELLS, FACTORED>(a, &vec![0; BATCH]);
    let r = bad.rows[0].as_mut().unwrap();
    r.scalars[output_column::<FACTORED>()] -= p2(denominator_bits::<FACTORED>()).invert().unwrap();
    r.digits[2][0] = f(1);
    reject(k, &bad, "fractional output preserving field equation");
    let mut bad = circuit::<CELLS, FACTORED>(a, &vec![0; BATCH]);
    let r = bad.rows[0].as_mut().unwrap();
    r.scalars[output_column::<FACTORED>()] = f(-1);
    r.digits[1] = digits((BIAS - 1) as u128, 24);
    r.digits[2][remainder_digits::<FACTORED>() - 1] = f(4);
    reject(k, &bad, "remainder equals denominator");
    // Recompute arithmetic using first-cell coefficients for inputs just
    // outside that cell or domain. The local/gap integer bounds must reject.
    for x in [-4 * S - 1, -4 * S + w / CELLS as i64 + 1, 2 * S + 1] {
        let mut bad = circuit::<CELLS, FACTORED>(a, &vec![-4 * S; BATCH]);
        let r = bad.rows[0].as_mut().unwrap();
        let t = CELLS as i64 * (x + 4 * S);
        let (y, rem) = evaluate::<FACTORED>(a, 0, t, x);
        assert!((-BIAS..BIAS).contains(&y));
        let signed_digits = |value: i64| {
            if value < 0 {
                let mut ds = vec![Fr::ZERO; local_digits::<CELLS>()];
                ds[0] = f(value);
                ds
            } else {
                let bits = 2 * local_digits::<CELLS>();
                let mut ds = digits(value as u128 % (1u128 << bits), local_digits::<CELLS>());
                ds[local_digits::<CELLS>() - 1] += f((value >> bits) * 4);
                ds
            }
        };
        r.scalars[0] = f(x);
        r.scalars[output_column::<FACTORED>()] = f(y);
        if FACTORED {
            r.scalars[8] = field_big(&polynomial(a, 0, t));
        }
        r.digits[0] = signed_digits(t);
        r.digits[1] = digits((y + BIAS) as u128, 24);
        r.digits[2] = digits(rem, remainder_digits::<FACTORED>());
        r.digits[3] = signed_digits(w - 1 - t);
        r.digits[4] = signed_digits(x + 4 * S);
        reject(
            k,
            &bad,
            "wrong interval / out of domain with recomputed output",
        );
    }
    for g in [0, 3, 4] {
        let mut bad = base.clone();
        let r = bad.rows[0].as_mut().unwrap();
        let last = local_digits::<CELLS>() - 1;
        let delta = f(2) - r.digits[g][last];
        r.digits[g][last] = f(2);
        r.digits[g][last - 1] -= delta * f(4);
        reject(k, &bad, "invalid top digit preserving represented integer");
    }
    let mut bad = base.clone();
    let r = bad.rows[0].as_mut().unwrap();
    let half = f(2).invert().unwrap();
    r.scalars[0] += half;
    r.digits[4][0] += half;
    r.digits[0][0] += f(CELLS as i64) * half;
    r.digits[3][0] -= f(CELLS as i64) * half;
    reject(
        k,
        &bad,
        "fractional public input with preserved coordinate equations",
    );
    for i in 0..2 {
        let mut ps = public(&base);
        ps[i][0] += Fr::ONE;
        assert!(MockProver::run(k, &base, ps)?.verify().is_err());
    }
    let modulus = BigInt::parse_bytes(
        b"21888242871839275222246405745257275088548364400416034343698204186575808495617",
        10,
    )
    .unwrap();
    let polynomial_bound = a
        .coefficients
        .iter()
        .map(|co| {
            co.iter().enumerate().fold(BigInt::from(0), |b, (i, v)| {
                b + BigInt::from(v.unsigned_abs())
                    * BigInt::from(w).pow(i as u32)
                    * BigInt::from(S).pow(3 - i as u32)
            })
        })
        .max()
        .unwrap();
    // Bounded coefficients and T give an integer P with |P|<p; Z=P in Fr.
    // This second bound proves the final integer X*P-Y*S^4-R cannot wrap.
    let bound = BigInt::from(BIAS + 1) * BigInt::from(denominator::<FACTORED>())
        + &polynomial_bound * BigInt::from(if FACTORED { 4 * S } else { 1 });
    assert!(polynomial_bound < modulus);
    let mut intermediate_floor_differences = 0usize;
    if FACTORED {
        for (x, expected) in a.inputs.iter().zip(&a.expected_outputs) {
            let j = (((x + 4 * S) * CELLS as i64 / w) as usize).min(CELLS - 1);
            let t = (x + 4 * S) * CELLS as i64 - j as i64 * w;
            let phi_floor = polynomial(a, j, t).div_floor(&BigInt::from(S).pow(3));
            let two_stage = (BigInt::from(*x) * phi_floor).div_floor(&BigInt::from(S));
            if two_stage != BigInt::from(*expected) {
                intermediate_floor_differences += 1;
            }
        }
        assert!(
            intermediate_floor_differences > 0,
            "no example distinguishes one final floor from two stages"
        );
    }
    assert!(bound < modulus);
    save(
        out,
        &json!({"passed":true,"id":a.id,"minimum_k":k,"lower_k_rejected":true,"batch_size":BATCH,
        "advice_columns":advice,"lookup_arguments":lookups,"table_columns":cs.num_fixed_columns(),"degree":5,
        "blinding_factors":cs.blinding_factors(),"table_rows":table_rows,"range_table_rows":4,
        "boundary_count":a.boundary_inputs.len(),"circuit_boundary_count":circuit_boundaries.len(),"circuit_boundary_inputs":circuit_boundaries,
        "exact_uniform_cells":CELLS,"normalized_width_units":w,"coordinate":"T=M*(X+4*S)-6*S*j",
        "local_digits":14,"gap_digits":14,"integer_input_digits":14,"digit_base":4,"short_top_digit_max":1,"full_integer_outputs_checked":16384,"negative_checks_passed":true,
        "no_wrap_bound":bound.to_string(),"polynomial_numerator_bound":polynomial_bound.to_string(),
        "z_gate_enabled":FACTORED,"z_tamper_rejected":FACTORED,"one_final_floor":true,
        "intermediate_phi_floor_different_outputs":intermediate_floor_differences,"field_modulus":modulus.to_string()}),
    )
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn rss() -> u64 {
    unsafe {
        let mut info: libc::mach_task_basic_info_data_t = std::mem::zeroed();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        assert_eq!(
            libc::task_info(
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                &mut info as *mut _ as *mut libc::integer_t,
                &mut count
            ),
            0
        );
        info.resident_size
    }
}
#[cfg(not(target_os = "macos"))]
fn rss() -> u64 {
    fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find(|s| s.starts_with("VmRSS:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
}
#[derive(Serialize)]
struct Sample {
    seconds: f64,
    resident_bytes: u64,
}

fn measure<const CELLS: usize, const FACTORED: bool>(
    a: Case,
    out: &Path,
    params_path: &Path,
    k: u32,
    mode: &str,
    round: usize,
) -> AnyResult<()> {
    assert_eq!(std::env::var("RAYON_NUM_THREADS").as_deref(), Ok("4"));
    assert_eq!(k, minimum_k::<CELLS, FACTORED>());
    assert!(!out.exists());
    fs::create_dir(out)?;
    let setup_start = Instant::now();
    let params =
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?, SerdeFormat::Processed)?;
    assert_eq!(params.k(), k);
    let empty = Uniform::<CELLS, FACTORED> {
        table: table::<CELLS, FACTORED>(&a),
        rows: vec![None; BATCH],
    };
    let vk = keygen_vk(&params, &empty)?;
    let pk = keygen_pk(&params, vk, &empty)?;
    let keygen_and_params_seconds = setup_start.elapsed().as_secs_f64();
    let batch_ids: Vec<usize> = match mode {
        "full" => (0..4096).collect(),
        "paired" => (0..16)
            .map(|i| (i * 256 + (round - 1) * 7) % 4096)
            .collect(),
        "pilot" => vec![0],
        _ => panic!("unknown mode"),
    };
    let mut all_ids = vec![batch_ids[0]];
    all_ids.extend(&batch_ids);
    let mut trials = vec![];
    let mut total = 0.;
    let mut peak = 0;
    let mut maxgap = 0f64;
    for (trial, id) in all_ids.into_iter().enumerate() {
        let xs = &a.inputs[id * BATCH..(id + 1) * BATCH];
        let s = circuit::<CELLS, FACTORED>(&a, xs);
        let ps = public(&s);
        assert_eq!(
            s.rows
                .iter()
                .map(|r| r.as_ref().unwrap().y)
                .collect::<Vec<_>>(),
            a.expected_outputs[id * BATCH..(id + 1) * BATCH]
        );
        let inst: &[&[Fr]] = &[&ps[0], &ps[1]];
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let barrier = Arc::new(Barrier::new(2));
        let ready = barrier.clone();
        let sampler = thread::spawn(move || {
            ready.wait();
            let mut samples = vec![];
            while !flag.load(Ordering::Acquire) {
                samples.push((Instant::now(), rss()));
                thread::sleep(Duration::from_millis(1));
            }
            samples
        });
        barrier.wait();
        let proving = [s];
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
        let before = rss();
        let start = Instant::now();
        let result = create_proof::<
            KZGCommitmentScheme<Bn256>,
            ProverSHPLONK<'_, Bn256>,
            Challenge255<G1Affine>,
            _,
            Blake2bWrite<Vec<u8>, G1Affine, Challenge255<G1Affine>>,
            _,
        >(&params, &pk, &proving, &[inst], OsRng, &mut transcript);
        let proof = transcript.finalize();
        let end = Instant::now();
        let after = rss();
        stop.store(true, Ordering::Release);
        let samples = sampler.join().unwrap();
        result?;
        let seconds = (end - start).as_secs_f64();
        let mut trace = vec![Sample {
            seconds: 0.,
            resident_bytes: before,
        }];
        trace.extend(
            samples
                .into_iter()
                .filter(|(t, _)| *t >= start && *t <= end)
                .map(|(t, r)| Sample {
                    seconds: (t - start).as_secs_f64(),
                    resident_bytes: r,
                }),
        );
        trace.push(Sample {
            seconds,
            resident_bytes: after,
        });
        let pp = trace.iter().map(|s| s.resident_bytes).max().unwrap();
        let gap = trace
            .windows(2)
            .map(|p| p[1].seconds - p[0].seconds)
            .fold(0f64, f64::max);
        let verify = |bytes: &[u8], ins: &[&[Fr]]| {
            let mut reader = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(bytes);
            verify_proof::<
                KZGCommitmentScheme<Bn256>,
                VerifierSHPLONK<'_, Bn256>,
                Challenge255<G1Affine>,
                Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
                SingleStrategy<'_, Bn256>,
            >(
                &params,
                pk.get_vk(),
                SingleStrategy::new(&params),
                &[ins],
                &mut reader,
            )
        };
        let vs = Instant::now();
        verify(&proof, inst)?;
        let verify_seconds = vs.elapsed().as_secs_f64();
        if trial == 0 {
            let mut bad = proof.clone();
            let last = bad.len() - 1;
            bad[last] ^= 1;
            assert!(verify(&bad, inst).is_err());
            let mut wrong = ps[1].clone();
            wrong[0] += Fr::ONE;
            assert!(verify(&proof, &[&ps[0], &wrong]).is_err());
        }
        fs::write(out.join(format!("trial_{trial:04}.proof")), &proof)?;
        fs::write(
            out.join(format!("trial_{trial:04}_memory.json")),
            serde_json::to_vec(&trace)?,
        )?;
        let record = json!({"trial":trial,"batch_id":id,"warmup":trial==0,"operations":BATCH,
            "proving_seconds":seconds,"peak_proving_resident_bytes":pp,"resident_before_bytes":before,
            "resident_after_bytes":after,"memory_samples":trace.len(),"max_sampling_gap_seconds":gap,
            "verify_seconds":verify_seconds,"verified":true,"proof_bytes":proof.len()});
        save(out.join(format!("trial_{trial:04}.json")), &record)?;
        trials.push(record);
        if trial > 0 {
            total += seconds;
            peak = peak.max(pp);
            maxgap = maxgap.max(gap);
        }
        if trial % 64 == 0 {
            println!(
                "{} k{} {} trial {}/{} verified; cumulative proving {:.3}s",
                a.id,
                k,
                mode,
                trial,
                batch_ids.len(),
                total
            );
        }
    }
    let cs = pk.get_vk().cs();
    save(
        out.join("results.json"),
        &json!({"id":a.id,"k":k,"domain_rows":1u64<<k,"mode":mode,"round":round,
        "batch_size":BATCH,"measured_proofs":batch_ids.len(),"operations":batch_ids.len()*BATCH,
        "total_proving_seconds":total,"mean_proof_seconds":total/batch_ids.len() as f64,
        "peak_proving_resident_bytes":peak,"max_sampling_gap_seconds":maxgap,"keygen_and_params_seconds":keygen_and_params_seconds,
        "advice_columns":cs.num_advice_columns(),"fixed_columns":cs.num_fixed_columns(),"lookup_arguments":cs.lookups().len(),
        "constraint_degree":cs.degree(),"extended_domain_rows":1u64<<pk.get_vk().get_domain().extended_k(),
        "table_rows":table::<CELLS, FACTORED>(&a).len(),"range_table_rows":4,"threads":4,"batch_ids":batch_ids,
        "all_verified":true,"warmup_tamper_checks_passed":true,"trials":trials}),
    )
}

fn dispatch<const CELLS: usize, const FACTORED: bool>(args: &[String], a: Case) -> AnyResult<()> {
    assert_eq!(a.input_scale, S);
    assert_eq!(a.coefficient_scale, C);
    assert_eq!(a.normalized_width_units, 6 * S);
    assert_eq!(a.coefficients.len(), CELLS);
    assert!(a.coefficients.iter().all(|r| r.len() == 4));
    assert_eq!(a.inputs.len(), 16384);
    assert_eq!(a.expected_outputs.len(), 16384);
    if args[1] == "check" {
        checks::<CELLS, FACTORED>(&a, Path::new(&args[3]))
    } else {
        assert_eq!(args[1], "measure");
        measure::<CELLS, FACTORED>(
            a,
            Path::new(&args[3]),
            Path::new(&args[4]),
            args[5].parse()?,
            &args[6],
            args[7].parse()?,
        )
    }
}
fn main() -> AnyResult<()> {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "params" {
        let mut p = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(&args[2])?,
            SerdeFormat::Processed,
        )?;
        let out = Path::new(&args[3]);
        assert!(!out.exists());
        fs::create_dir(out)?;
        for k in [5] {
            p.downsize(k);
            p.write_custom(
                &mut fs::File::create(out.join(format!("k{k}.bin")))?,
                SerdeFormat::Processed,
            )?;
        }
        return Ok(());
    }
    let a: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    match a.id.as_str() {
        "H05" => dispatch::<12, false>(&args, a),
        "PH10" => dispatch::<10, true>(&args, a),
        _ => panic!("unknown case"),
    }
}
