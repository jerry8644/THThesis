//! Repaired uniform Hermite H05/H025/H0125 benchmark; identical cubic layouts.
//! Fixed tuple lookup, exact integer arithmetic,
//! one final floor, bounded quotient/remainder, and public input/output binding.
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
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

const S: i64 = 1 << 24;
const Y_BIAS: i64 = 1 << 47;
const CRT_BITS: usize = 48;
const CRT_MODULUS: i64 = 1 << CRT_BITS;

// SHIFT=6 means width 6; SHIFT=12/13 mean width 2/3. 0/1/2 retain
// dyadic widths; active H05/H025/H0125 use direct bounded high-byte tables.
fn is_wide<const SHIFT: usize>() -> bool {
    SHIFT == 6 || SHIFT >= 10
}
fn width<const SHIFT: usize>() -> i64 {
    if SHIFT == 6 {
        6 * S
    } else if SHIFT >= 10 {
        (SHIFT as i64 - 10) * S
    } else {
        S >> SHIFT
    }
}
fn cell_count<const SHIFT: usize>() -> usize {
    if is_wide::<SHIFT>() {
        (6 * S / width::<SHIFT>()) as usize
    } else {
        6 << SHIFT
    }
}
fn low_bytes<const SHIFT: usize>() -> usize {
    if is_wide::<SHIFT>() {
        4
    } else {
        3
    }
}
fn bytes(v: u64, n: usize) -> Vec<u8> {
    (0..n).map(|i| ((v >> (8 * i)) & 255) as u8).collect()
}
fn mod_seeds(c: &[i64]) -> Vec<i64> {
    let d = c.len() - 1;
    if d < 9 {
        return vec![];
    }
    vec![
        c[d].rem_euclid(CRT_MODULUS),
        ((c[d - 1] as i128 * S as i128).rem_euclid(CRT_MODULUS as i128)) as i64,
    ]
}

#[derive(Clone, Deserialize)]
struct Case {
    id: String,
    formula_kind: String,
    phi_factored: bool,
    input_scale: i64,
    coefficient_scale: i64,
    degree: usize,
    width_units: i64,
    coefficients: Vec<Vec<i64>>,
    inputs: Vec<i64>,
    expected_outputs: Vec<i64>,
    boundary_inputs: Vec<i64>,
    boundary_outputs: Vec<i64>,
}

#[derive(Clone, Debug)]
struct Row {
    x: i64,
    index: i64,
    low: Vec<u8>,
    gap: Vec<u8>,
    mod_seeds: Vec<i64>,
    mod_values: Vec<Vec<u8>>,
    mod_carries: Vec<Vec<u8>>,
    endpoint: i64,
    c: Vec<i64>,
    y: i64,
    // Used only by adversarial checks; normal witnesses always use None.
    y_override: Option<Fr>,
    low_high_override: Option<Fr>,
    ybytes: [u8; 6],
    remainder: Vec<u8>,
}

fn field(v: i64) -> Fr {
    if v < 0 {
        -Fr::from(v.unsigned_abs())
    } else {
        Fr::from(v as u64)
    }
}
fn pow2(n: usize) -> Fr {
    (0..n).fold(Fr::ONE, |a, _| a + a)
}
fn constant(v: i64) -> Expression<Fr> {
    Expression::Constant(field(v))
}

fn row(case: &Case, x: i64) -> Row {
    assert!((-4 * S..=2 * S).contains(&x));
    let j = (((x + 4 * S) / case.width_units) as usize).min(case.coefficients.len() - 1);
    let t = x + 4 * S - j as i64 * case.width_units;
    let endpoint = i64::from(t == case.width_units);
    let low = t - endpoint * case.width_units;
    let c = case.coefficients[j].clone();
    let mut numerator = BigInt::from(0);
    if case.phi_factored {
        assert_eq!(case.degree, 2);
        assert_eq!(c.len(), 2);
        numerator = BigInt::from(x) * (BigInt::from(c[0]) * S + BigInt::from(c[1]) * t);
    } else {
        for (k, v) in c.iter().enumerate() {
            numerator += BigInt::from(*v)
                * BigInt::from(t).pow(k as u32)
                * BigInt::from(S).pow((case.degree - k) as u32);
        }
    }
    let (y, r) = numerator.div_mod_floor(&BigInt::from(S).pow(case.degree as u32));
    let y = y.to_i64().unwrap();
    assert!((-Y_BIAS..Y_BIAS).contains(&y));
    let (_, mut rem) = r.to_bytes_le();
    rem.resize(3 * case.degree, 0);
    assert_eq!(rem.len(), 3 * case.degree);
    let seeds = mod_seeds(&c);
    let mut mod_values = vec![];
    let mut mod_carries = vec![];
    if case.degree >= 9 {
        let mut z = seeds[0] as u128;
        for j in 1..=case.degree {
            let v = z * t as u128 + if j == 1 { seeds[1] as u128 } else { 0 };
            let carry = v / (CRT_MODULUS as u128);
            z = v % (CRT_MODULUS as u128);
            assert!(carry < (1 << 32));
            mod_values.push(bytes(z as u64, CRT_BITS / 8));
            mod_carries.push(bytes(carry as u64, 4));
        }
        assert_eq!(z, (&r % BigInt::from(CRT_MODULUS)).to_u128().unwrap());
    }
    Row {
        x,
        index: j as i64 + 1,
        low: bytes(low as u64, if case.width_units > S { 4 } else { 3 }),
        gap: if case.width_units > S {
            bytes((case.width_units - 1 - low) as u64, 4)
        } else {
            vec![]
        },
        mod_seeds: seeds,
        mod_values,
        mod_carries,
        endpoint,
        c,
        y,
        y_override: None,
        low_high_override: None,
        ybytes: std::array::from_fn(|i| (((y + Y_BIAS) >> (8 * i)) & 255) as u8),
        remainder: rem,
    }
}

#[derive(Clone, Debug)]
struct Config {
    q: Selector,
    x: Column<Advice>,
    index: Column<Advice>,
    low: Vec<Column<Advice>>,
    gap: Vec<Column<Advice>>,
    mod_seeds: Vec<Column<Advice>>,
    mod_values: Vec<Vec<Column<Advice>>>,
    mod_carries: Vec<Vec<Column<Advice>>>,
    tmod_seeds: Vec<TableColumn>,
    endpoint: Column<Advice>,
    c: Vec<Column<Advice>>,
    y: Column<Advice>,
    ybytes: [Column<Advice>; 6],
    remainder: Vec<Column<Advice>>,
    tag: TableColumn,
    ti: TableColumn,
    tc: Vec<TableColumn>,
    byte: TableColumn,
    short_byte: Option<TableColumn>,
    public_x: Column<Instance>,
    public_y: Column<Instance>,
}

#[derive(Clone)]
struct Gelu<
    const D: usize,
    const SHIFT: usize,
    const FACTORED: bool,
    const UNSAFE_HIGH_TEST: bool = false,
> {
    table: Vec<Vec<i64>>,
    rows: Vec<Option<Row>>,
}

impl<const D: usize, const SHIFT: usize, const FACTORED: bool, const UNSAFE_HIGH_TEST: bool>
    Circuit<Fr> for Gelu<D, SHIFT, FACTORED, UNSAFE_HIGH_TEST>
{
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        Self {
            table: self.table.clone(),
            rows: vec![None; self.rows.len()],
        }
    }
    fn configure(meta: &mut ConstraintSystem<Fr>) -> Config {
        let q = meta.complex_selector();
        let x = meta.advice_column();
        let index = meta.advice_column();
        let low: Vec<_> = (0..low_bytes::<SHIFT>())
            .map(|_| meta.advice_column())
            .collect();
        let gap: Vec<_> = (0..if is_wide::<SHIFT>() { 4 } else { 0 })
            .map(|_| meta.advice_column())
            .collect();
        let mod_seeds: Vec<_> = (0..if D >= 9 { 2 } else { 0 })
            .map(|_| meta.advice_column())
            .collect();
        let tmod_seeds: Vec<_> = (0..mod_seeds.len())
            .map(|_| meta.lookup_table_column())
            .collect();
        let mod_values: Vec<Vec<_>> = (0..if D >= 9 { D } else { 0 })
            .map(|_| (0..CRT_BITS / 8).map(|_| meta.advice_column()).collect())
            .collect();
        let mod_carries: Vec<Vec<_>> = (0..if D >= 9 { D } else { 0 })
            .map(|_| (0..4).map(|_| meta.advice_column()).collect())
            .collect();
        let endpoint = meta.advice_column();
        let c: Vec<_> = (0..if FACTORED { 2 } else { D + 1 })
            .map(|_| meta.advice_column())
            .collect();
        let y = meta.advice_column();
        let ybytes = std::array::from_fn(|_| meta.advice_column());
        let remainder: Vec<_> = (0..3 * D).map(|_| meta.advice_column()).collect();
        let tag = meta.lookup_table_column();
        let ti = meta.lookup_table_column();
        let tc: Vec<_> = (0..if FACTORED { 2 } else { D + 1 })
            .map(|_| meta.lookup_table_column())
            .collect();
        let byte = meta.lookup_table_column();
        // Direct membership proves an integer high byte: H05 0..127,
        // H025 0..63, and H0125 0..31.
        // Scaled-only membership also admits fractional values in Fr.
        let short_byte = if SHIFT > 0 {
            Some(meta.lookup_table_column())
        } else {
            None
        };
        let public_x = meta.instance_column();
        let public_y = meta.instance_column();
        for col in [x, y] {
            meta.enable_equality(col);
        }
        meta.enable_equality(public_x);
        meta.enable_equality(public_y);
        meta.lookup("fixed complete coefficient row", |m| {
            let s = m.query_selector(q);
            let mut v = vec![
                (s.clone(), tag),
                (s.clone() * m.query_advice(index, Rotation::cur()), ti),
            ];
            for (a, t) in c.iter().zip(&tc) {
                v.push((s.clone() * m.query_advice(*a, Rotation::cur()), *t));
            }
            for (a, t) in mod_seeds.iter().zip(&tmod_seeds) {
                v.push((s.clone() * m.query_advice(*a, Rotation::cur()), *t));
            }
            v
        });
        for (i, col) in low.iter().enumerate() {
            meta.lookup("bounded local input byte", |m| {
                let factor = if i == 2 && !is_wide::<SHIFT>() {
                    1 << SHIFT
                } else {
                    1
                };
                if SHIFT > 0 && i == 2 && !UNSAFE_HIGH_TEST {
                    vec![(
                        m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                        short_byte.unwrap(),
                    )]
                } else {
                    vec![(
                        m.query_selector(q)
                            * m.query_advice(*col, Rotation::cur())
                            * constant(factor),
                        byte,
                    )]
                }
            });
        }
        for col in ybytes
            .iter()
            .chain(remainder.iter())
            .chain(gap.iter())
            .chain(mod_values.iter().flatten())
            .chain(mod_carries.iter().flatten())
        {
            meta.lookup("bounded quotient or remainder byte", |m| {
                vec![(
                    m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                    byte,
                )]
            });
        }
        meta.create_gate("integer GELU and selection", |m| {
            let s = m.query_selector(q);
            let idx = m.query_advice(index, Rotation::cur());
            let e = m.query_advice(endpoint, Rotation::cur());
            let low_value = low.iter().enumerate().fold(constant(0), |a, (i, col)| {
                a + m.query_advice(*col, Rotation::cur()) * Expression::Constant(pow2(8 * i))
            });
            let width = width::<SHIFT>();
            let t = low_value.clone() + e.clone() * constant(width);
            let xx = m.query_advice(x, Rotation::cur());
            let yy = m.query_advice(y, Rotation::cur());
            let ys = ybytes.iter().enumerate().fold(constant(0), |a, (i, col)| {
                a + m.query_advice(*col, Rotation::cur()) * Expression::Constant(pow2(8 * i))
            });
            let rem = remainder
                .iter()
                .enumerate()
                .fold(constant(0), |a, (i, col)| {
                    a + m.query_advice(*col, Rotation::cur()) * Expression::Constant(pow2(8 * i))
                });
            let polynomial = if FACTORED {
                xx.clone()
                    * (m.query_advice(c[1], Rotation::cur()) * t.clone()
                        + m.query_advice(c[0], Rotation::cur()) * constant(S))
            } else {
                let mut p = m.query_advice(c[D], Rotation::cur());
                for k in (0..D).rev() {
                    p = p * t.clone()
                        + m.query_advice(c[k], Rotation::cur())
                            * Expression::Constant(pow2(24 * (D - k)));
                }
                p
            };
            let mut gates = vec![
                s.clone()
                    * (xx + constant(4 * S)
                        - (idx.clone() - constant(1)) * constant(width)
                        - t.clone()),
                s.clone() * e.clone() * (e.clone() - constant(1)),
                s.clone() * e.clone() * low_value.clone(),
                s.clone() * e * (idx - constant(cell_count::<SHIFT>() as i64)),
                s.clone() * (ys - yy.clone() - constant(Y_BIAS)),
                s.clone() * (polynomial - yy * Expression::Constant(pow2(24 * D)) - rem),
            ];
            if is_wide::<SHIFT>() {
                let g = gap.iter().enumerate().fold(constant(0), |a, (i, col)| {
                    a + m.query_advice(*col, Rotation::cur()) * Expression::Constant(pow2(8 * i))
                });
                gates.push(s.clone() * (low_value + g - constant(width - 1)));
            }
            if D >= 9 {
                let mut z = m.query_advice(mod_seeds[0], Rotation::cur());
                for j in 0..D {
                    let next = mod_values[j]
                        .iter()
                        .enumerate()
                        .fold(constant(0), |a, (i, col)| {
                            a + m.query_advice(*col, Rotation::cur())
                                * Expression::Constant(pow2(8 * i))
                        });
                    let carry =
                        mod_carries[j]
                            .iter()
                            .enumerate()
                            .fold(constant(0), |a, (i, col)| {
                                a + m.query_advice(*col, Rotation::cur())
                                    * Expression::Constant(pow2(8 * i))
                            });
                    let added = if j == 0 {
                        m.query_advice(mod_seeds[1], Rotation::cur())
                    } else {
                        constant(0)
                    };
                    gates.push(
                        s.clone()
                            * (z * t.clone() + added
                                - carry * constant(CRT_MODULUS)
                                - next.clone()),
                    );
                    z = next;
                }
                let low_rem = remainder[..CRT_BITS / 8].iter().enumerate().fold(
                    constant(0),
                    |a, (i, col)| {
                        a + m.query_advice(*col, Rotation::cur())
                            * Expression::Constant(pow2(8 * i))
                    },
                );
                gates.push(s * (z - low_rem));
            }
            gates
        });
        Config {
            q,
            x,
            index,
            low,
            gap,
            mod_seeds,
            mod_values,
            mod_carries,
            tmod_seeds,
            endpoint,
            c,
            y,
            ybytes,
            remainder,
            tag,
            ti,
            tc,
            byte,
            short_byte,
            public_x,
            public_y,
        }
    }
    fn synthesize(&self, c: Config, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
        layouter.assign_table(
            || "fixed GELU tuples",
            |mut table| {
                for j in 0..=self.table.len() {
                    table.assign_cell(
                        || "active",
                        c.tag,
                        j,
                        || Value::known(Fr::from(u64::from(j > 0))),
                    )?;
                    table.assign_cell(|| "id", c.ti, j, || Value::known(Fr::from(j as u64)))?;
                    for k in 0..if FACTORED { 2 } else { D + 1 } {
                        let value = if j == 0 { 0 } else { self.table[j - 1][k] };
                        table.assign_cell(
                            || "coefficient",
                            c.tc[k],
                            j,
                            || Value::known(field(value)),
                        )?;
                    }
                    let seeds = if j == 0 {
                        vec![0; c.tmod_seeds.len()]
                    } else {
                        mod_seeds(&self.table[j - 1])
                    };
                    for (col, v) in c.tmod_seeds.iter().zip(seeds) {
                        table.assign_cell(|| "mod seed", *col, j, || Value::known(field(v)))?;
                    }
                }
                Ok(())
            },
        )?;
        layouter.assign_table(
            || "bytes",
            |mut table| {
                for j in 0..256 {
                    table.assign_cell(|| "byte", c.byte, j, || Value::known(Fr::from(j as u64)))?;
                }
                Ok(())
            },
        )?;
        if let Some(short_byte) = c.short_byte {
            layouter.assign_table(
                || "dyadic bounded local high byte",
                |mut table| {
                    for j in 0..(256 >> SHIFT) {
                        table.assign_cell(
                            || "direct bounded high digit",
                            short_byte,
                            j,
                            || Value::known(Fr::from(j as u64)),
                        )?;
                    }
                    Ok(())
                },
            )?;
        }
        let cells = layouter.assign_region(
            || "GELU operations",
            |mut region| {
                let mut cells = Vec::with_capacity(self.rows.len());
                for (i, row) in self.rows.iter().enumerate() {
                    c.q.enable(&mut region, i)?;
                    let value = |f: fn(&Row) -> i64| {
                        row.as_ref()
                            .map(|r| Value::known(field(f(r))))
                            .unwrap_or(Value::unknown())
                    };
                    let xx = region.assign_advice(|| "x", c.x, i, || value(|r| r.x))?;
                    let yy = region.assign_advice(
                        || "y",
                        c.y,
                        i,
                        || {
                            row.as_ref()
                                .map(|r| Value::known(r.y_override.unwrap_or_else(|| field(r.y))))
                                .unwrap_or(Value::unknown())
                        },
                    )?;
                    region.assign_advice(|| "index", c.index, i, || value(|r| r.index))?;
                    region.assign_advice(|| "endpoint", c.endpoint, i, || value(|r| r.endpoint))?;
                    for k in 0..low_bytes::<SHIFT>() {
                        region.assign_advice(
                            || "input byte",
                            c.low[k],
                            i,
                            || {
                                row.as_ref()
                                    .map(|r| {
                                        Value::known(if k == 2 {
                                            r.low_high_override
                                                .unwrap_or_else(|| Fr::from(r.low[k] as u64))
                                        } else {
                                            Fr::from(r.low[k] as u64)
                                        })
                                    })
                                    .unwrap_or(Value::unknown())
                            },
                        )?;
                    }
                    for k in 0..c.gap.len() {
                        region.assign_advice(
                            || "upper bound byte",
                            c.gap[k],
                            i,
                            || {
                                row.as_ref()
                                    .map(|r| Value::known(Fr::from(r.gap[k] as u64)))
                                    .unwrap_or(Value::unknown())
                            },
                        )?;
                    }
                    for k in 0..c.mod_seeds.len() {
                        region.assign_advice(
                            || "mod seed",
                            c.mod_seeds[k],
                            i,
                            || {
                                row.as_ref()
                                    .map(|r| Value::known(field(r.mod_seeds[k])))
                                    .unwrap_or(Value::unknown())
                            },
                        )?;
                    }
                    for j in 0..c.mod_values.len() {
                        for k in 0..CRT_BITS / 8 {
                            region.assign_advice(
                                || "mod residue byte",
                                c.mod_values[j][k],
                                i,
                                || {
                                    row.as_ref()
                                        .map(|r| Value::known(Fr::from(r.mod_values[j][k] as u64)))
                                        .unwrap_or(Value::unknown())
                                },
                            )?;
                        }
                        for k in 0..4 {
                            region.assign_advice(
                                || "mod carry byte",
                                c.mod_carries[j][k],
                                i,
                                || {
                                    row.as_ref()
                                        .map(|r| Value::known(Fr::from(r.mod_carries[j][k] as u64)))
                                        .unwrap_or(Value::unknown())
                                },
                            )?;
                        }
                    }
                    for k in 0..if FACTORED { 2 } else { D + 1 } {
                        region.assign_advice(
                            || "coefficient",
                            c.c[k],
                            i,
                            || {
                                row.as_ref()
                                    .map(|r| Value::known(field(r.c[k])))
                                    .unwrap_or(Value::unknown())
                            },
                        )?;
                    }
                    for k in 0..6 {
                        region.assign_advice(
                            || "output byte",
                            c.ybytes[k],
                            i,
                            || {
                                row.as_ref()
                                    .map(|r| Value::known(Fr::from(r.ybytes[k] as u64)))
                                    .unwrap_or(Value::unknown())
                            },
                        )?;
                    }
                    for k in 0..3 * D {
                        region.assign_advice(
                            || "remainder byte",
                            c.remainder[k],
                            i,
                            || {
                                row.as_ref()
                                    .map(|r| Value::known(Fr::from(r.remainder[k] as u64)))
                                    .unwrap_or(Value::unknown())
                            },
                        )?;
                    }
                    cells.push((xx.cell(), yy.cell()));
                }
                Ok(cells)
            },
        )?;
        for (i, (x, y)) in cells.into_iter().enumerate() {
            layouter.constrain_instance(x, c.public_x, i)?;
            layouter.constrain_instance(y, c.public_y, i)?;
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc exposes the exact Darwin task_info ABI used here.
fn rss() -> u64 {
    unsafe {
        let mut info: libc::mach_task_basic_info_data_t = std::mem::zeroed();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        let result = libc::task_info(
            libc::mach_task_self(),
            libc::MACH_TASK_BASIC_INFO,
            &mut info as *mut _ as *mut libc::integer_t,
            &mut count,
        );
        assert_eq!(result, 0, "task_info resident memory failed");
        info.resident_size
    }
}
#[cfg(not(target_os = "macos"))]
fn rss() -> u64 {
    let text = fs::read_to_string("/proc/self/status").unwrap();
    text.lines()
        .find(|x| x.starts_with("VmRSS:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
}

#[derive(Serialize)]
struct MemorySample {
    seconds: f64,
    resident_bytes: u64,
}

fn check<const D: usize, const SHIFT: usize, const FACTORED: bool>(
    case: &Case,
) -> serde_json::Value {
    let mut expected_boundaries = Vec::new();
    for j in 0..=case.coefficients.len() {
        let boundary = -4 * S + j as i64 * case.width_units;
        for delta in [-1_i64, 0, 1] {
            let x = boundary + delta;
            if (-4 * S..=2 * S).contains(&x) {
                expected_boundaries.push(x);
            }
        }
    }
    expected_boundaries.sort_unstable();
    expected_boundaries.dedup();
    assert_eq!(case.boundary_inputs, expected_boundaries);
    for (x, expected) in case.boundary_inputs.iter().zip(&case.boundary_outputs) {
        assert_eq!(
            row(case, *x).y,
            *expected,
            "boundary integer output mismatch"
        );
    }
    let rows: Vec<_> = case
        .boundary_inputs
        .iter()
        .map(|x| Some(row(case, *x)))
        .collect();
    let circuit = Gelu::<D, SHIFT, FACTORED> {
        table: case.coefficients.clone(),
        rows,
    };
    let px: Vec<_> = case.boundary_inputs.iter().map(|x| field(*x)).collect();
    let py: Vec<_> = case.boundary_outputs.iter().map(|x| field(*x)).collect();
    let instances = vec![px, py];
    MockProver::run(10, &circuit, instances.clone())
        .unwrap()
        .assert_satisfied();
    let mut rejected = Vec::new();
    for mode in 0..9 {
        let mut bad = circuit.clone();
        let r = bad.rows[0].as_mut().unwrap();
        let label = match mode {
            0 => {
                r.y += 1;
                "wrong output"
            }
            1 => {
                r.c[0] += 1;
                "coefficient not in table"
            }
            2 => {
                r.index += 1;
                "wrong cell"
            }
            3 => {
                r.low[0] ^= 1;
                "wrong local coordinate"
            }
            4 => {
                r.remainder[0] ^= 1;
                "wrong remainder"
            }
            5 => {
                r.ybytes[0] ^= 1;
                "wrong quotient range decomposition"
            }
            6 => {
                r.endpoint = 2;
                "nonboolean endpoint"
            }
            7 => {
                r.endpoint = 1;
                "endpoint on nonfinal cell"
            }
            _ => {
                r.index = 0;
                r.c.fill(0);
                "inactive table row"
            }
        };
        assert!(
            MockProver::run(10, &bad, instances.clone())
                .unwrap()
                .verify()
                .is_err(),
            "{label} accepted"
        );
        rejected.push(label);
    }
    let mut bad_inputs = instances.clone();
    bad_inputs[0][0] += Fr::ONE;
    assert!(MockProver::run(10, &circuit, bad_inputs)
        .unwrap()
        .verify()
        .is_err());
    rejected.push("public input mismatch");
    let mut bad_outputs = instances.clone();
    bad_outputs[1][0] += Fr::ONE;
    assert!(MockProver::run(10, &circuit, bad_outputs)
        .unwrap()
        .verify()
        .is_err());
    rejected.push("public output mismatch");
    for (index, x, label) in [
        (0, -4 * S - 1, "input below -4"),
        (case.boundary_inputs.len() - 1, 2 * S + 1, "input above 2"),
    ] {
        let mut bad = circuit.clone();
        bad.rows[index].as_mut().unwrap().x = x;
        let mut changed = instances.clone();
        changed[0][index] = field(x);
        assert!(
            MockProver::run(10, &bad, changed)
                .unwrap()
                .verify()
                .is_err(),
            "{label} accepted"
        );
        rejected.push(label);
    }
    // Construct a fake output that DOES preserve the core field equation.
    // The denominator is invertible in Fr; without bounded integer output this
    // would be a legal field answer despite being an incorrect integer floor.
    let mut bad = circuit.clone();
    let r = bad.rows[0].as_mut().unwrap();
    assert!(r.remainder.iter().all(|v| *v == 0));
    let denominator = pow2(24 * D);
    let forged_y = field(r.y) - denominator.invert().unwrap();
    r.y_override = Some(forged_y);
    r.remainder[0] = 1;
    assert_eq!(forged_y * denominator + Fr::ONE, field(r.y) * denominator);
    let mut changed = instances.clone();
    changed[1][0] = forged_y;
    assert!(
        MockProver::run(10, &bad, changed)
            .unwrap()
            .verify()
            .is_err(),
        "field-equation-valid wrong quotient accepted"
    );
    rejected.push("field-equation-valid quotient rejected by bounded output");
    let mut fractional_control = serde_json::Value::Null;
    if SHIFT > 0 {
        let refresh = |r: &mut Row, t: i64| {
            let n = if FACTORED {
                BigInt::from(r.x) * (BigInt::from(r.c[0]) * S + BigInt::from(r.c[1]) * t)
            } else {
                r.c.iter().enumerate().fold(BigInt::from(0), |a, (k, v)| {
                    a + BigInt::from(*v)
                        * BigInt::from(t).pow(k as u32)
                        * BigInt::from(S).pow((D - k) as u32)
                })
            };
            let (yy, rr) = n.div_mod_floor(&BigInt::from(S).pow(D as u32));
            r.y = yy.to_i64().unwrap();
            r.ybytes = std::array::from_fn(|i| (((r.y + Y_BIAS) >> (8 * i)) & 255) as u8);
            r.remainder = rr.to_bytes_le().1;
            r.remainder.resize(3 * D, 0);
        };
        // The upper endpoint must select the next cell; only the domain's
        // final endpoint may use the circuit's separately constrained flag.
        let mut bad = circuit.clone();
        let r = bad.rows[0].as_mut().unwrap();
        r.low = vec![0, 0, (256 >> SHIFT) as u8];
        r.endpoint = 0;
        r.x = -4 * S + case.width_units;
        refresh(r, case.width_units);
        let mut changed = instances.clone();
        changed[0][0] = field(r.x);
        changed[1][0] = field(r.y);
        assert!(MockProver::run(10, &bad, changed)
            .unwrap()
            .verify()
            .is_err());
        rejected.push("local upper bound rejected by direct short-byte table");
        // A regression-only unsafe circuit demonstrates the former bug. It is
        // never selectable by CLI. Production directly looks up the high digit.
        let mut fractional = circuit.clone();
        let r = fractional.rows[0].as_mut().unwrap();
        r.low = vec![255, 255, 0];
        r.low_high_override = Some(Fr::from(255) * Fr::from(1u64 << SHIFT).invert().unwrap());
        r.endpoint = 0;
        let t = 65535 + 255 * (65536 >> SHIFT);
        r.x = -4 * S + t;
        assert_eq!(
            field(65535) + r.low_high_override.unwrap() * field(65536),
            field(t)
        );
        refresh(r, t);
        let attack_x = r.x;
        let attack_y = r.y;
        let correct_y = row(case, r.x).y;
        assert_ne!(
            attack_y, correct_y,
            "regression must demonstrate wrong output"
        );
        let mut changed = instances.clone();
        changed[0][0] = field(r.x);
        changed[1][0] = field(r.y);
        let unsafe_test = Gelu::<D, SHIFT, FACTORED, true> {
            table: fractional.table.clone(),
            rows: fractional.rows.clone(),
        };
        MockProver::run(10, &unsafe_test, changed.clone())
            .unwrap()
            .assert_satisfied();
        assert!(MockProver::run(10, &fractional, changed)
            .unwrap()
            .verify()
            .is_err());
        rejected.push("fractional high byte wrong-cell attack; unsafe control accepted, direct short table rejected");
        fractional_control = json!({"unsafe_scaled_only_lookup_accepted":true,
            "production_short_table_rejected":true,"unsafe_variant_available_to_cli":false,
            "attack_input_ticks":attack_x,"attack_local_ticks":t,"wrong_output_ticks":attack_y,
            "correct_output_ticks":correct_y,"high_digit_numerator":255,"high_digit_denominator":1u64<<SHIFT,
            "direct_high_digit_range":[0,(256>>SHIFT)-1]});
    }
    if is_wide::<SHIFT>() {
        let mut bad = circuit.clone();
        bad.rows[0].as_mut().unwrap().gap[0] ^= 1;
        assert!(MockProver::run(10, &bad, instances.clone())
            .unwrap()
            .verify()
            .is_err());
        rejected.push("wrong wide-cell upper bound");
    }
    if D >= 9 {
        for mode in 0..3 {
            let mut bad = circuit.clone();
            let r = bad.rows[0].as_mut().unwrap();
            let label = match mode {
                0 => {
                    r.mod_seeds[0] += 1;
                    "wrong CRT table seed"
                }
                1 => {
                    r.mod_values[0][0] ^= 1;
                    "wrong CRT residue"
                }
                _ => {
                    r.mod_carries[0][0] ^= 1;
                    "wrong CRT carry"
                }
            };
            assert!(MockProver::run(10, &bad, instances.clone())
                .unwrap()
                .verify()
                .is_err());
            rejected.push(label);
        }
        // Deliberately construct a false integer answer that DOES satisfy the
        // field equation: N' = N + p. Only the extra modulo check rejects it.
        let p = BigInt::parse_bytes(
            b"21888242871839275222246405745257275088548364400416034343698204186575808495617",
            10,
        )
        .unwrap();
        let mut bad = circuit.clone();
        let r = bad.rows[0].as_mut().unwrap();
        let old_rem = BigInt::from_bytes_le(num_bigint::Sign::Plus, &r.remainder);
        let (delta, new_rem) = (&old_rem + &p).div_mod_floor(&BigInt::from(S).pow(D as u32));
        r.y += delta.to_i64().unwrap();
        assert!((-Y_BIAS..Y_BIAS).contains(&r.y));
        r.ybytes = std::array::from_fn(|i| (((r.y + Y_BIAS) >> (8 * i)) & 255) as u8);
        r.remainder = new_rem.to_bytes_le().1;
        r.remainder.resize(3 * D, 0);
        let mut altered_instances = instances.clone();
        altered_instances[1][0] = field(r.y);
        assert!(MockProver::run(10, &bad, altered_instances)
            .unwrap()
            .verify()
            .is_err());
        rejected.push("field-wrap false quotient and remainder");
    }
    json!({"passed":true,"boundary_cases":case.boundary_inputs.len(),"rejected_mutations":rejected,
        "fractional_byte_control":fractional_control})
}

fn execute<const D: usize, const SHIFT: usize, const FACTORED: bool>(
    case: Case,
    out: &Path,
    params_dir: &Path,
    repeats: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(D, 3);
    assert!(!FACTORED);
    assert!((1..=3).contains(&SHIFT));
    assert_eq!(case.degree, D);
    assert_eq!(case.input_scale, S);
    assert_eq!(case.coefficient_scale, 1_i64 << 40);
    assert_eq!(case.phi_factored, FACTORED);
    assert_eq!(
        case.formula_kind,
        if FACTORED {
            "phi_linear_times_x"
        } else {
            "hermite3"
        }
    );
    assert_eq!(case.inputs.len(), 16_384);
    assert_eq!(case.inputs.len(), case.expected_outputs.len());
    assert_eq!(case.boundary_inputs.len(), case.boundary_outputs.len());
    assert_eq!(std::env::var("RAYON_NUM_THREADS").as_deref(), Ok("4"));
    assert_eq!(case.width_units, width::<SHIFT>());
    assert_eq!(case.coefficients.len(), cell_count::<SHIFT>());
    assert!(case
        .coefficients
        .iter()
        .all(|r| r.len() == if FACTORED { 2 } else { D + 1 }));
    // Check the actual fixed table against the full uniqueness modulus before
    // proving. Never rely on a polynomial equality modulo p alone if it wraps.
    let p = BigInt::parse_bytes(
        b"21888242871839275222246405745257275088548364400416034343698204186575808495617",
        10,
    )
    .unwrap();
    let denominator = BigInt::from(S).pow(D as u32);
    for coefficients in &case.coefficients {
        let mut bound = BigInt::from(Y_BIAS + 1) * &denominator;
        if FACTORED {
            bound += BigInt::from(4 * S)
                * (BigInt::from(coefficients[0].unsigned_abs()) * S
                    + BigInt::from(coefficients[1].unsigned_abs()) * case.width_units);
        } else {
            for (k, v) in coefficients.iter().enumerate() {
                bound += BigInt::from(v.unsigned_abs())
                    * BigInt::from(case.width_units).pow(k as u32)
                    * BigInt::from(S).pow((D - k) as u32);
            }
        }
        assert!(
            bound < &p * BigInt::from(if D >= 9 { CRT_MODULUS } else { 1 }),
            "unsafe integer bound"
        );
    }
    fs::create_dir(out)?;
    let mut layout = ConstraintSystem::<Fr>::default();
    let _ = Gelu::<D, SHIFT, FACTORED>::configure(&mut layout);
    assert_eq!(layout.num_advice_columns(), if FACTORED { 21 } else { 26 });
    assert_eq!(layout.num_fixed_columns(), if FACTORED { 6 } else { 8 });
    assert_eq!(layout.num_selectors(), 1);
    assert_eq!(layout.lookups().len(), if FACTORED { 16 } else { 19 });
    assert_eq!(layout.degree(), 5);
    fs::write(
        out.join("layout_checks.json"),
        serde_json::to_vec_pretty(&json!({
            "passed":true,"advice_columns":layout.num_advice_columns(),
            "lookup_table_columns":layout.num_fixed_columns(),
            "selector_columns":layout.num_selectors(),
            "post_selector_fixed_columns_expected":layout.num_fixed_columns()+1,
            "lookup_arguments":layout.lookups().len(),"constraint_degree":layout.degree(),
            "instance_columns":layout.num_instance_columns(),
            "short_top_byte_table":[0,(256>>SHIFT)-1]
        }))?,
    )?;
    let checks = check::<D, SHIFT, FACTORED>(&case);
    fs::write(
        out.join("constraint_checks.json"),
        serde_json::to_vec_pretty(&checks)?,
    )?;
    println!("{}: boundary and tamper checks passed", case.id);
    let rows: Vec<_> = case
        .inputs
        .iter()
        .zip(&case.expected_outputs)
        .map(|(x, y)| {
            let r = row(&case, *x);
            assert_eq!(r.y, *y, "independent integer evaluation mismatch");
            Some(r)
        })
        .collect();
    fs::write(
        out.join("full_integer_output_check.json"),
        serde_json::to_vec_pretty(
            &json!({"passed":true,"operations":case.inputs.len(),"exact_python_rust_outputs_match":true}),
        )?,
    )?;
    if std::env::var_os("GELU_CHECKS_ONLY").is_some() {
        return Ok(());
    }
    let circuit = Gelu::<D, SHIFT, FACTORED> {
        table: case.coefficients.clone(),
        rows,
    };
    let ix: Vec<_> = case.inputs.iter().map(|x| field(*x)).collect();
    let iy: Vec<_> = case.expected_outputs.iter().map(|y| field(*y)).collect();
    let instances: &[&[Fr]] = &[&ix, &iy];
    let k = ((case.inputs.len() + 256).next_power_of_two()).trailing_zeros();
    assert_eq!(k, 15);
    MockProver::run(k, &circuit, vec![ix.clone(), iy.clone()])?.assert_satisfied();
    let mut cs = ConstraintSystem::<Fr>::default();
    let _ = Gelu::<D, SHIFT, FACTORED>::configure(&mut cs);
    fs::create_dir_all(params_dir)?;
    let params_path = params_dir.join(format!("k{k}.bin"));
    let start = Instant::now();
    let params = if params_path.exists() {
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&params_path)?, SerdeFormat::Processed)?
    } else {
        let p = ParamsKZG::<Bn256>::setup(k, OsRng);
        p.write_custom(&mut fs::File::create(&params_path)?, SerdeFormat::Processed)?;
        p
    };
    assert_eq!(params.k(), k);
    let params_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let empty = circuit.without_witnesses();
    let vk = keygen_vk(&params, &empty)?;
    let pk = keygen_pk(&params, vk, &empty)?;
    let keygen_seconds = start.elapsed().as_secs_f64();
    assert_eq!(cs.num_advice_columns(), if FACTORED { 21 } else { 26 });
    assert_eq!(
        pk.get_vk().cs().num_fixed_columns(),
        if FACTORED { 7 } else { 9 }
    );
    assert_eq!(cs.lookups().len(), if FACTORED { 16 } else { 19 });
    assert_eq!(cs.degree(), 5);
    println!(
        "{}: k={}, gate degree={}, keys ready",
        case.id,
        k,
        cs.degree()
    );
    let mut records = Vec::new();
    for trial in 0..=repeats {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let sampler = thread::spawn(move || {
            let mut samples = Vec::new();
            while !flag.load(Ordering::Acquire) {
                let value = rss();
                samples.push((Instant::now(), value));
                thread::sleep(Duration::from_millis(5));
            }
            samples
        });
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
        let proving_circuits = [circuit.clone()];
        let before = rss();
        let start = Instant::now();
        let result = create_proof::<
            KZGCommitmentScheme<Bn256>,
            ProverSHPLONK<'_, Bn256>,
            Challenge255<G1Affine>,
            _,
            Blake2bWrite<Vec<u8>, G1Affine, Challenge255<G1Affine>>,
            _,
        >(
            &params,
            &pk,
            &proving_circuits,
            &[instances],
            OsRng,
            &mut transcript,
        );
        let proof = transcript.finalize();
        let end = Instant::now();
        let after = rss();
        stop.store(true, Ordering::Release);
        let sampled = sampler.join().unwrap();
        result?;
        let seconds = (end - start).as_secs_f64();
        let mut trace = vec![MemorySample {
            seconds: 0.,
            resident_bytes: before,
        }];
        trace.extend(
            sampled
                .into_iter()
                .filter(|(t, _)| *t >= start && *t <= end)
                .map(|(t, r)| MemorySample {
                    seconds: (t - start).as_secs_f64(),
                    resident_bytes: r,
                }),
        );
        trace.push(MemorySample {
            seconds,
            resident_bytes: after,
        });
        let peak = trace.iter().map(|r| r.resident_bytes).max().unwrap();
        let max_sampling_gap_seconds = trace
            .windows(2)
            .map(|w| w[1].seconds - w[0].seconds)
            .fold(0_f64, f64::max);
        let verify_start = Instant::now();
        let verify = |bytes: &[u8], inst: &[&[Fr]]| {
            let strategy = SingleStrategy::new(&params);
            let mut reader = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(bytes);
            verify_proof::<
                KZGCommitmentScheme<Bn256>,
                VerifierSHPLONK<'_, Bn256>,
                Challenge255<G1Affine>,
                Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
                SingleStrategy<'_, Bn256>,
            >(&params, pk.get_vk(), strategy, &[inst], &mut reader)
        };
        verify(&proof, instances)?;
        let verify_seconds = verify_start.elapsed().as_secs_f64();
        if trial == 0 {
            let mut corrupt = proof.clone();
            let last = corrupt.len() - 1;
            corrupt[last] ^= 1;
            assert!(verify(&corrupt, instances).is_err());
            let mut wrong = iy.clone();
            wrong[0] += Fr::ONE;
            assert!(verify(&proof, &[&ix, &wrong]).is_err());
        }
        fs::write(out.join(format!("trial_{trial}.proof")), &proof)?;
        fs::write(
            out.join(format!("trial_{trial}_memory.json")),
            serde_json::to_vec(&trace)?,
        )?;
        let record = json!({"trial":trial,"warmup":trial==0,"proving_seconds":seconds,
            "resident_before_bytes":before,"resident_after_bytes":after,"peak_proving_resident_bytes":peak,
            "incremental_peak_bytes":peak.saturating_sub(before),"memory_samples":trace.len(),
            "max_sampling_gap_seconds":max_sampling_gap_seconds,
            "verify_seconds":verify_seconds,"verified":true,"proof_bytes":proof.len()});
        fs::write(
            out.join(format!("trial_{trial}.json")),
            serde_json::to_vec_pretty(&record)?,
        )?;
        println!(
            "{} trial {}: {:.3} s, {:.1} MiB peak, verified",
            case.id,
            trial,
            seconds,
            peak as f64 / 1048576.
        );
        records.push(record);
    }
    let report = json!({"id":case.id,"degree":D,"interval":width::<SHIFT>() as f64/S as f64,
        "cells":case.coefficients.len(),"operations":case.inputs.len(),"k":k,"domain_rows":1u64<<k,
        "constraint_degree":cs.degree(),"advice_columns":cs.num_advice_columns(),
        "fixed_columns":pk.get_vk().cs().num_fixed_columns(),"lookup_arguments":cs.lookups().len(),
        "lookup_table_columns":cs.num_fixed_columns(),"instance_columns":cs.num_instance_columns(),
        "formula_kind":case.formula_kind,"phi_factored":FACTORED,"extended_domain_rows":131072,
        "input_scale":S,"coefficient_output_scale":1u64<<40,
        "extra_modulo_bits":if D>=9 {CRT_BITS}else{0},
        "threads":std::env::var("RAYON_NUM_THREADS").unwrap_or_default(),
        "params_seconds":params_seconds,"keygen_seconds":keygen_seconds,
        "memory":"Process resident bytes from mach_task_basic_info, 5 ms samples within proving; includes existing keys/params/witness and allocator retention",
        "checks":checks,"proof_tamper_and_wrong_public_output_rejected":true,"trials":records});
    fs::write(
        out.join("results.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() == 5,
        "usage: hermite_width_bench CASE.json NEW_OUTPUT PARAMS_DIR REPEATS"
    );
    let case: Case = serde_json::from_slice(&fs::read(&args[1])?)?;
    let out = Path::new(&args[2]);
    let params = Path::new(&args[3]);
    let repeats = args[4].parse()?;
    match (
        case.id.as_str(),
        case.formula_kind.as_str(),
        case.phi_factored,
        case.degree,
        case.width_units,
    ) {
        ("H05", "hermite3", false, 3, v) if v == S / 2 => {
            execute::<3, 1, false>(case, out, params, repeats)
        }
        ("H025", "hermite3", false, 3, v) if v == S / 4 => {
            execute::<3, 2, false>(case, out, params, repeats)
        }
        ("H0125", "hermite3", false, 3, v) if v == S / 8 => {
            execute::<3, 3, false>(case, out, params, repeats)
        }
        _ => panic!("unsupported or contradictory H05/H025/H0125 case"),
    }
}
