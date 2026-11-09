//! Side experiment: 16 inputs/proof, original byte semantics checked by nibbles.
//! P18 k5/k6 is an identical-circuit capacity control; PL48 uses k6.
//! All original coefficients, integer ranges and final rounding are preserved.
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
const W: i64 = S / 8;
const D: i64 = 1 << 48;
const BATCH: usize = 16;
type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
fn f(v: i64) -> Fr {
    if v < 0 {
        -Fr::from(v.unsigned_abs())
    } else {
        Fr::from(v as u64)
    }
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
    coefficients: Vec<Vec<i64>>,
    inputs: Vec<i64>,
    expected_outputs: Vec<i64>,
    boundary_inputs: Vec<i64>,
    boundary_outputs: Vec<i64>,
    #[serde(default)]
    row_left_units: Vec<i64>,
    #[serde(default)]
    row_width_units: Vec<i64>,
}

// Scalar order: X, row-id, B, A, Y, then [L,max_T,sign] or [endpoint].
// Digit groups: low, output+bias, remainder, then [gap,scope] for P18.
#[derive(Clone, Debug)]
struct Row {
    scalars: Vec<Fr>,
    digits: Vec<Vec<Fr>>,
    y: i64,
}
fn digits(v: i64, n: usize) -> Vec<Fr> {
    assert!(v >= 0 && (v as u64) < (1u64 << (4 * n)));
    (0..n)
        .map(|i| Fr::from(((v as u64 >> (4 * i)) & 15) as u64))
        .collect()
}
fn table<const F: bool>(a: &Case) -> Vec<Vec<i64>> {
    let mut out: Vec<Vec<i64>> = a
        .coefficients
        .iter()
        .enumerate()
        .map(|(i, co)| {
            if F {
                vec![
                    1,
                    i as i64 + 1,
                    co[0],
                    co[1],
                    a.row_left_units[i],
                    a.row_width_units[i] - 1,
                ]
            } else {
                vec![1, i as i64 + 1, co[0], co[1]]
            }
        })
        .collect();
    if F {
        out.push(vec![1, 19, C, 0, 7 * S / 2, S / 2]);
    }
    out.insert(0, vec![0; if F { 6 } else { 4 }]);
    out
}
fn make_row<const F: bool>(a: &Case, x: i64) -> Row {
    assert!((-4 * S..=2 * S).contains(&x));
    let (id, b, slope, low, extras, n, extra_digits) = if F {
        let u = x.abs();
        let sign = i64::from(x < 0);
        let tab = table::<true>(a);
        let rr = tab
            .iter()
            .skip(1)
            .find(|r| u >= r[4] && u <= r[4] + r[5])
            .unwrap();
        let t = u - rr[4];
        let gap = rr[5] - t;
        let scope = (2 + 2 * sign) * S - u;
        (
            rr[1],
            rr[2],
            rr[3],
            t,
            vec![f(rr[4]), f(rr[5]), f(sign)],
            BigInt::from(u)
                * (BigInt::from(rr[2]) * S + BigInt::from(rr[3]) * t - BigInt::from(sign) * C * S),
            vec![digits(gap, 6), digits(scope, 8)],
        )
    } else {
        let j = ((x + 4 * S) / W).min(47) as usize;
        let t = x + 4 * S - j as i64 * W;
        let ep = i64::from(t == W);
        let co = &a.coefficients[j];
        (
            j as i64 + 1,
            co[0],
            co[1],
            t - ep * W,
            vec![f(ep)],
            BigInt::from(x) * (BigInt::from(co[0]) * S + BigInt::from(co[1]) * t),
            vec![],
        )
    };
    let (y, rem) = n.div_mod_floor(&BigInt::from(D));
    let y = y.to_i64().unwrap();
    assert!((-BIAS..BIAS).contains(&y));
    let mut scalars = vec![f(x), f(id), f(b), f(slope), f(y)];
    scalars.extend(extras);
    let mut ds = vec![
        digits(low, 6),
        digits(y + BIAS, 12),
        digits(rem.to_i64().unwrap(), 12),
    ];
    ds.extend(extra_digits);
    Row {
        scalars,
        digits: ds,
        y,
    }
}

// A fully recomputed wrong P18 selection: arithmetic and public values match,
// while an out-of-range local/scope digit must be rejected by the lookup.
fn forced_p18(a: &Case, x: i64, id: usize) -> Row {
    let tab = table::<true>(a);
    let r = &tab[id];
    let u = x.abs();
    let sign = i64::from(x < 0);
    let t = u - r[4];
    let gap = r[5] - t;
    let scope = (2 + 2 * sign) * S - u;
    let n = BigInt::from(u)
        * (BigInt::from(r[2]) * S + BigInt::from(r[3]) * t - BigInt::from(sign) * C * S);
    let (y, rem) = n.div_mod_floor(&BigInt::from(D));
    let y = y.to_i64().unwrap();
    let signed_digits = |v: i64, n: usize| {
        if v >= 0 {
            digits(v, n)
        } else {
            let mut ds = vec![Fr::ZERO; n];
            ds[0] = f(v);
            ds
        }
    };
    Row {
        scalars: vec![
            f(x),
            f(id as i64),
            f(r[2]),
            f(r[3]),
            f(y),
            f(r[4]),
            f(r[5]),
            f(sign),
        ],
        digits: vec![
            signed_digits(t, 6),
            digits(y + BIAS, 12),
            digits(rem.to_i64().unwrap(), 12),
            signed_digits(gap, 6),
            signed_digits(scope, 8),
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
    nibble: TableColumn,
    short: Option<TableColumn>,
    px: Column<Instance>,
    py: Column<Instance>,
}
#[derive(Clone, Debug)]
struct Small<const F: bool> {
    table: Vec<Vec<i64>>,
    rows: Vec<Option<Row>>,
}
impl<const F: bool> Circuit<Fr> for Small<F> {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        Self {
            table: self.table.clone(),
            rows: vec![None; BATCH],
        }
    }
    fn configure(m: &mut ConstraintSystem<Fr>) -> Config {
        let q = m.complex_selector();
        let scalars: Vec<_> = (0..if F { 8 } else { 6 })
            .map(|_| m.advice_column())
            .collect();
        let lengths = if F {
            vec![6, 12, 12, 6, 8]
        } else {
            vec![6, 12, 12]
        };
        let digits: Vec<Vec<_>> = lengths
            .iter()
            .map(|n| (0..*n).map(|_| m.advice_column()).collect())
            .collect();
        let tuple: Vec<_> = (0..if F { 6 } else { 4 })
            .map(|_| m.lookup_table_column())
            .collect();
        let nibble = m.lookup_table_column();
        let short = if F {
            None
        } else {
            Some(m.lookup_table_column())
        };
        let px = m.instance_column();
        let py = m.instance_column();
        m.enable_equality(scalars[0]);
        m.enable_equality(scalars[4]);
        m.enable_equality(px);
        m.enable_equality(py);
        m.lookup("complete coefficient tuple", |m| {
            let q = m.query_selector(q);
            let ids = if F {
                vec![1, 2, 3, 5, 6]
            } else {
                vec![1, 2, 3]
            };
            let mut v = vec![(q.clone(), tuple[0])];
            for (i, col) in ids.iter().zip(tuple.iter().skip(1)) {
                v.push((
                    q.clone() * m.query_advice(scalars[*i], Rotation::cur()),
                    *col,
                ));
            }
            v
        });
        for (group, cols) in digits.iter().enumerate() {
            for (j, col) in cols.iter().enumerate() {
                // PL48 local coordinate is exactly 21 bits: high nibble 0..1.
                let tab = if !F && group == 0 && j == 5 {
                    short.unwrap()
                } else {
                    nibble
                };
                m.lookup("bounded integer nibble", |m| {
                    vec![(
                        m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                        tab,
                    )]
                });
            }
        }
        m.create_gate("unchanged exact integer Phi formula", |m| {
            let q = m.query_selector(q);
            let s: Vec<_> = scalars
                .iter()
                .map(|col| m.query_advice(*col, Rotation::cur()))
                .collect();
            let ds: Vec<_> = digits
                .iter()
                .map(|cols| {
                    cols.iter().enumerate().fold(c(0), |v, (i, col)| {
                        v + m.query_advice(*col, Rotation::cur()) * c(1i64 << (4 * i))
                    })
                })
                .collect();
            let mut gates = vec![ds[1].clone() - s[4].clone() - c(BIAS)];
            let numerator = if F {
                let u = s[5].clone() + ds[0].clone();
                let sign = s[7].clone();
                gates.extend([
                    sign.clone() * (sign.clone() - c(1)),
                    s[0].clone() - (c(1) - c(2) * sign.clone()) * u.clone(),
                    ds[0].clone() + ds[3].clone() - s[6].clone(),
                    u.clone() + ds[4].clone() - (c(2) + c(2) * sign.clone()) * c(S),
                ]);
                u * (s[2].clone() * c(S) + s[3].clone() * ds[0].clone() - sign * c(C) * c(S))
            } else {
                let e = s[5].clone();
                let t = ds[0].clone() + e.clone() * c(W);
                gates.extend([
                    s[0].clone() + c(4 * S) - (s[1].clone() - c(1)) * c(W) - t.clone(),
                    e.clone() * (e.clone() - c(1)),
                    e.clone() * ds[0].clone(),
                    e * (s[1].clone() - c(48)),
                ]);
                s[0].clone() * (s[2].clone() * c(S) + s[3].clone() * t)
            };
            gates.push(numerator - s[4].clone() * c(D) - ds[2].clone());
            gates.into_iter().map(|g| q.clone() * g).collect::<Vec<_>>()
        });
        Config {
            q,
            scalars,
            digits,
            tuple,
            nibble,
            short,
            px,
            py,
        }
    }
    fn synthesize(&self, c: Config, mut l: impl Layouter<Fr>) -> Result<(), Error> {
        assert_eq!(self.rows.len(), BATCH);
        l.assign_table(
            || "coefficients and control rows",
            |mut t| {
                for (j, r) in self.table.iter().enumerate() {
                    for (col, v) in c.tuple.iter().zip(r) {
                        t.assign_cell(|| "tuple", *col, j, || Value::known(f(*v)))?;
                    }
                }
                Ok(())
            },
        )?;
        l.assign_table(
            || "0..15",
            |mut t| {
                for j in 0..16 {
                    t.assign_cell(
                        || "nibble",
                        c.nibble,
                        j,
                        || Value::known(Fr::from(j as u64)),
                    )?;
                }
                Ok(())
            },
        )?;
        if let Some(col) = c.short {
            l.assign_table(
                || "0..1 local high nibble",
                |mut t| {
                    for j in 0..2 {
                        t.assign_cell(|| "short", col, j, || Value::known(Fr::from(j as u64)))?;
                    }
                    Ok(())
                },
            )?;
        }
        let cells = l.assign_region(
            || "16 operations",
            |mut r| {
                let mut pairs = vec![];
                for (i, row) in self.rows.iter().enumerate() {
                    c.q.enable(&mut r, i)?;
                    let mut cells = vec![];
                    for (j, col) in c.scalars.iter().enumerate() {
                        cells.push(
                            r.assign_advice(
                                || "scalar",
                                *col,
                                i,
                                || {
                                    row.as_ref()
                                        .map(|v| Value::known(v.scalars[j]))
                                        .unwrap_or(Value::unknown())
                                },
                            )?
                            .cell(),
                        );
                    }
                    for (g, cols) in c.digits.iter().enumerate() {
                        for (j, col) in cols.iter().enumerate() {
                            r.assign_advice(
                                || "nibble",
                                *col,
                                i,
                                || {
                                    row.as_ref()
                                        .map(|v| Value::known(v.digits[g][j]))
                                        .unwrap_or(Value::unknown())
                                },
                            )?;
                        }
                    }
                    pairs.push((cells[0], cells[4]));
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
fn circuit<const F: bool>(a: &Case, inputs: &[i64]) -> Small<F> {
    assert_eq!(inputs.len(), BATCH);
    Small {
        table: table::<F>(a),
        rows: inputs.iter().map(|x| Some(make_row::<F>(a, *x))).collect(),
    }
}
fn public<const F: bool>(s: &Small<F>) -> Vec<Vec<Fr>> {
    vec![
        s.rows
            .iter()
            .map(|r| r.as_ref().unwrap().scalars[0])
            .collect(),
        s.rows
            .iter()
            .map(|r| r.as_ref().unwrap().scalars[4])
            .collect(),
    ]
}
fn reject<const F: bool>(k: u32, s: &Small<F>, label: &str) {
    assert!(
        MockProver::run(k, s, public(s)).unwrap().verify().is_err(),
        "attack accepted: {label}"
    );
}
fn checks<const F: bool>(a: &Case, out: &Path) -> AnyResult<()> {
    assert_eq!(a.input_scale, S);
    assert_eq!(a.coefficient_scale, C);
    assert_eq!(a.coefficients.len(), if F { 18 } else { 48 });
    assert_eq!(a.inputs.len(), 16384);
    assert_eq!(a.expected_outputs.len(), 16384);
    let k = if F { 5 } else { 6 };
    let mut cs = ConstraintSystem::<Fr>::default();
    Small::<F>::configure(&mut cs);
    assert_eq!(cs.num_advice_columns(), if F { 52 } else { 36 });
    assert_eq!(cs.lookups().len(), if F { 45 } else { 31 });
    assert_eq!(cs.degree(), 5);
    for (x, y) in a.inputs.iter().zip(&a.expected_outputs) {
        assert_eq!(make_row::<F>(a, *x).y, *y);
    }
    for (x, y) in a.boundary_inputs.iter().zip(&a.boundary_outputs) {
        assert_eq!(make_row::<F>(a, *x).y, *y);
    }
    for xs in a.boundary_inputs.chunks(BATCH) {
        let mut block = xs.to_vec();
        block.resize(BATCH, xs[0]);
        let s = circuit::<F>(a, &block);
        MockProver::run(k, &s, public(&s))?.assert_satisfied();
        if F {
            MockProver::run(6, &s, public(&s))?.assert_satisfied();
        }
    }
    let base = circuit::<F>(a, &a.inputs[..BATCH]);
    // Empty instances avoid MockProver's public-length panic at k4. Table
    // assignment itself must still reject the smaller domain before verify.
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let smaller = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        MockProver::run(k - 1, &base, vec![vec![], vec![]])
    }));
    std::panic::set_hook(previous_hook);
    assert!(
        match smaller {
            Err(_) => true,
            Ok(r) => r.is_err(),
        },
        "smaller domain unexpectedly fits"
    );
    let mut labels = vec![];
    for (idx, label) in [
        (0, "input binding"),
        (1, "wrong cell id"),
        (2, "wrong B"),
        (3, "wrong A"),
        (4, "wrong output"),
    ] {
        let mut bad = base.clone();
        bad.rows[0].as_mut().unwrap().scalars[idx] += Fr::ONE;
        reject(k, &bad, label);
        labels.push(label);
    }
    for g in 0..base.rows[0].as_ref().unwrap().digits.len() {
        let mut bad = base.clone();
        bad.rows[0].as_mut().unwrap().digits[g][0] += Fr::ONE;
        reject(k, &bad, "inconsistent integer decomposition");
    }
    // Keep the represented integer unchanged, but forge digit 0 as 16 or 1/2.
    // The failed check must be digit membership, not the arithmetic equality.
    for forged in [f(16), f(2).invert().unwrap()] {
        let mut bad = base.clone();
        let ds = &mut bad.rows[0].as_mut().unwrap().digits[1];
        let delta = forged - ds[0];
        ds[0] = forged;
        ds[1] -= delta * f(16).invert().unwrap();
        reject(
            k,
            &bad,
            "noninteger/out-of-range nibble with unchanged integer",
        );
    }
    // Field equation still holds for Y'=Y-1/D, R'=R+1, but the signed range fails.
    let mut bad = circuit::<F>(a, &vec![0; BATCH]);
    let r = bad.rows[0].as_mut().unwrap();
    r.scalars[4] -= f(D).invert().unwrap();
    r.digits[2][0] = Fr::ONE;
    reject(k, &bad, "fractional quotient preserving field equation");
    // R'=R+D and Y'=Y-1 preserve the equation but exceed the 48-bit remainder.
    let mut bad = circuit::<F>(a, &vec![0; BATCH]);
    let r = bad.rows[0].as_mut().unwrap();
    r.scalars[4] = f(-1);
    r.digits[1] = digits(BIAS - 1, 12);
    r.digits[2][11] = f(16);
    reject(k, &bad, "remainder 2^48");
    if F {
        for (idx, label) in [
            (5, "false left endpoint"),
            (6, "false max T"),
            (7, "nonboolean sign"),
        ] {
            let mut bad = base.clone();
            bad.rows[0].as_mut().unwrap().scalars[idx] = f(2);
            reject(k, &bad, label);
        }
        let mut bad = circuit::<F>(a, &vec![2 * S; BATCH]);
        let r = bad.rows[0].as_mut().unwrap();
        r.scalars[0] = f(2 * S + 1);
        r.digits[0][0] += Fr::ONE;
        r.digits[3][0] -= Fr::ONE;
        r.digits[4][0] -= Fr::ONE;
        reject(k, &bad, "out of positive scope");
        for (x, id, label) in [
            (S / 4, 1, "previous cell at boundary"),
            (7 * S / 2 - 1, 19, "tail selected before threshold"),
            (-4 * S - 1, 19, "below original input domain"),
            (2 * S + 1, 13, "above positive input domain"),
        ] {
            let mut bad = base.clone();
            bad.rows[0] = Some(forced_p18(a, x, id));
            reject(k, &bad, label);
        }
    } else {
        let mut bad = circuit::<F>(a, &vec![-4 * S; BATCH]);
        let r = bad.rows[0].as_mut().unwrap();
        let t = W + 123;
        r.scalars[0] = f(-4 * S + t);
        r.digits[0] = digits(t, 6);
        let n = BigInt::from(-4 * S + t)
            * (BigInt::from(a.coefficients[0][0]) * S + BigInt::from(a.coefficients[0][1]) * t);
        let (y, rem) = n.div_mod_floor(&BigInt::from(D));
        let y = y.to_i64().unwrap();
        r.scalars[4] = f(y);
        r.digits[1] = digits(y + BIAS, 12);
        r.digits[2] = digits(rem.to_i64().unwrap(), 12);
        reject(k, &bad, "wrong cell beyond width, high nibble must be 0..1");
        let mut bad = base.clone();
        bad.rows[0].as_mut().unwrap().scalars[5] = f(2);
        reject(k, &bad, "nonboolean endpoint");
    }
    let mut wrong = public(&base);
    wrong[0][0] += Fr::ONE;
    assert!(MockProver::run(k, &base, wrong)?.verify().is_err());
    let mut wrong = public(&base);
    wrong[1][0] += Fr::ONE;
    assert!(MockProver::run(k, &base, wrong)?.verify().is_err());
    // All bounded expressions are far below the field modulus. N is at most
    // 4S*(|B|S+|A|S+CS); |Y|D+R <= (BIAS+1)D; digits are <=32 bits except Y/R.
    let modulus = BigInt::parse_bytes(
        b"21888242871839275222246405745257275088548364400416034343698204186575808495617",
        10,
    )
    .unwrap();
    let bound = table::<F>(a)
        .iter()
        .map(|r| {
            BigInt::from(4 * S)
                * (BigInt::from(r[2].unsigned_abs()) * S
                    + BigInt::from(r[3].unsigned_abs()) * S
                    + BigInt::from(C) * S)
                + BigInt::from(BIAS + 1) * D
        })
        .max()
        .unwrap();
    assert!(bound < modulus);
    save(
        out,
        &json!({"passed":true,"id":a.id,"minimum_k":k,"lower_k_rejected":true,
        "boundary_count":a.boundary_inputs.len(),"full_integer_outputs_checked":a.inputs.len(),
        "advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),
        "table_columns":cs.num_fixed_columns(),"degree":cs.degree(),"blinding_factors":cs.blinding_factors(),
        "table_rows":table::<F>(a).len(),"range_table_rows":16,"no_wrap_bound":bound.to_string(),
        "field_modulus":modulus.to_string(),"negative_checks_passed":true,"changed_scalars":labels}),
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

fn measure<const F: bool>(
    a: Case,
    out: &Path,
    params_path: &Path,
    k: u32,
    mode: &str,
    round: usize,
) -> AnyResult<()> {
    assert_eq!(std::env::var("RAYON_NUM_THREADS").as_deref(), Ok("4"));
    assert!(k == 6 || (F && k == 5));
    assert!(!out.exists());
    fs::create_dir(out)?;
    let setup_start = Instant::now();
    let params =
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?, SerdeFormat::Processed)?;
    assert_eq!(params.k(), k);
    let empty = Small::<F> {
        table: table::<F>(&a),
        rows: vec![None; BATCH],
    };
    let vk = keygen_vk(&params, &empty)?;
    let pk = keygen_pk(&params, vk, &empty)?;
    let keygen_and_params_seconds = setup_start.elapsed().as_secs_f64();
    let batch_ids: Vec<usize> = match mode {
        "full" => (0..1024).collect(),
        "paired" => (0..16).map(|i| (i * 64 + (round - 1) * 7) % 1024).collect(),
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
        let s = circuit::<F>(&a, xs);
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
        "table_rows":table::<F>(&a).len(),"range_table_rows":16,"threads":4,"batch_ids":batch_ids,
        "all_verified":true,"warmup_tamper_checks_passed":true,"trials":trials}),
    )
}

fn main() -> AnyResult<()> {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "params" {
        let mut params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(&args[2])?,
            SerdeFormat::Processed,
        )?;
        let target = Path::new(&args[3]);
        assert!(!target.exists());
        fs::create_dir(target)?;
        params.downsize(6);
        params.write_custom(
            &mut fs::File::create(target.join("k6.bin"))?,
            SerdeFormat::Processed,
        )?;
        params.downsize(5);
        params.write_custom(
            &mut fs::File::create(target.join("k5.bin"))?,
            SerdeFormat::Processed,
        )?;
        return Ok(());
    }
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    let folded = case.id == "P18";
    assert!(folded || case.id == "PL48");
    if args[1] == "check" {
        if folded {
            checks::<true>(&case, Path::new(&args[3]))?;
        } else {
            checks::<false>(&case, Path::new(&args[3]))?;
        }
    } else {
        assert_eq!(args[1], "measure");
        let k = args[5].parse()?;
        let round = args[7].parse()?;
        if folded {
            measure::<true>(
                case,
                Path::new(&args[3]),
                Path::new(&args[4]),
                k,
                &args[6],
                round,
            )?;
        } else {
            measure::<false>(
                case,
                Path::new(&args[3]),
                Path::new(&args[4]),
                k,
                &args[6],
                round,
            )?;
        }
    }
    Ok(())
}
