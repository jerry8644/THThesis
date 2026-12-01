//! One descriptor per tail. Use a table-bound anchor and one short offset to prove tail membership.
use ff::Field;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{
        create_proof, keygen_pk, keygen_vk, verify_proof, Advice, Circuit, Column,
        ConstraintSystem, Error, Expression, Instance, Selector, TableColumn, VerifyingKey,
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
use num_traits::{ToPrimitive, Zero};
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

#[derive(Clone, Deserialize, Serialize)]
struct Cell {
    kind: i64,
    left: i64,
    vl: i64,
    vr: i64,
    ml: i64,
    mr: i64,
    #[serde(default)]
    route: Option<Route>,
}
#[derive(Clone, Deserialize, Serialize)]
struct Route {
    lo: i64,
    hi: i64,
    tail: bool,
    identity: bool,
}

#[derive(Clone, Deserialize, Serialize)]
struct Input {
    kind: i64,
    x: i64,
    y: i64,
}
#[derive(Clone, Deserialize)]
struct Case {
    #[serde(default)]
    tiled_tails: bool,
    #[serde(default)]
    routed: bool,
    id: String,
    power: usize,
    shift: usize,
    cells: Vec<Cell>,
    inputs: Vec<Input>,
    boundaries: Vec<Input>,
}
fn field(x: i64) -> Fr {
    if x < 0 {
        -Fr::from(x.unsigned_abs())
    } else {
        Fr::from(x as u64)
    }
}
fn c(x: i64) -> Expression<Fr> {
    Expression::Constant(field(x))
}
fn pow2(n: usize) -> Fr {
    (0..n).fold(Fr::ONE, |x, _| x + x)
}
fn groups<const P: usize, const H: usize, const ROUTED: u8>() -> [(usize, usize); 5] {
    let mut at = 10;
    let distance_digits = (P - H + 1).div_ceil(4);
    [
        distance_digits,
        distance_digits,
        (P + 8).div_ceil(4),
        (3 * P - 2 * H).div_ceil(4),
        (P + 1).div_ceil(4),
    ]
    .map(|n| {
        let g = (at, n);
        at += n;
        g
    })
}
fn cols<const P: usize, const H: usize, const ROUTED: u8>() -> usize {
    let g = groups::<P, H, ROUTED>();
    g[4].0 + g[4].1
}
fn bias<const P: usize>() -> i64 {
    1i64 << (4 * (P + 8).div_ceil(4) - 1)
}
fn digits(v: &mut [Fr], start: usize, n: usize, x: BigInt) {
    assert!(x >= BigInt::zero() && x < (BigInt::from(1) << 4 * n));
    for i in 0..n {
        v[start + i] = Fr::from(((&x >> (4 * i)) & BigInt::from(15)).to_u64().unwrap());
    }
}
// Each fixed anchor certifies a window of exactly capacity consecutive ticks.
fn anchor_capacity<const P: usize, const H: usize, const ROUTED: u8>() -> i64 {
    1 << (4 * groups::<P, H, ROUTED>()[0].1)
}
fn tail_anchors(route: &Route, capacity: i64) -> Vec<i64> {
    let final_start = route.hi - (capacity - 1);
    assert!(route.tail && route.lo <= final_start);
    let mut anchors = vec![route.lo];
    while *anchors.last().unwrap() < final_start {
        anchors.push((anchors.last().unwrap() + capacity).min(final_start));
    }
    anchors
}
fn anchor_counts(cells: &[Cell], capacity: i64) -> [usize; 2] {
    std::array::from_fn(|index| {
        cells
            .iter()
            .filter(|cell| cell.kind == index as i64 + 1)
            .filter_map(|cell| cell.route.as_ref().filter(|route| route.tail))
            .map(|route| tail_anchors(route, capacity).len())
            .sum()
    })
}
fn cutoff<const P: usize>() -> i64 {
    match P {
        18 => 5,
        22 => 6,
        _ => unreachable!(),
    }
}
fn make_row<const P: usize, const H: usize, const ROUTED: u8>(
    cells: &[Cell],
    input: &Input,
) -> Vec<Fr> {
    let s = 1i64 << (P - H);
    let (index, cell) = cells
        .iter()
        .enumerate()
        .find(|(_, c)| {
            c.kind == input.kind
                && if ROUTED != 0 {
                    let route = c.route.as_ref().unwrap();
                    (route.lo..=route.hi).contains(&input.x)
                } else {
                    (c.left..=c.left + s).contains(&input.x)
                }
        })
        .expect("input outside fixed table");
    let route = cell.route.as_ref();
    let copy_x = (ROUTED != 0) && route.unwrap().identity;
    let tail = (ROUTED != 0) && route.unwrap().tail;
    let d = if tail { 0 } else { input.x - cell.left };
    let (lo, hi) = if ROUTED != 0 {
        let r = route.unwrap();
        (r.lo, r.hi)
    } else {
        (cell.left, cell.left + s)
    };
    let (y, r) = if tail {
        (
            BigInt::from(if copy_x { input.x } else { 0 }),
            BigInt::zero(),
        )
    } else {
        let t = BigInt::from(d);
        let w = BigInt::from(s);
        let w2 = w.pow(2);
        let w3 = w.pow(3);
        let t2 = t.pow(2);
        let t3 = t.pow(3);
        // Shared raw slope scale A: divide the exact common expression by w.
        // N=2^H*(V_l*H00+V_r*H01)+M_l*H10+M_r*H11, D=2^H*w^3.
        let n: BigInt = BigInt::from(1i64 << H)
            * (BigInt::from(cell.vl) * (2 * &t3 - 3 * &t2 * &w + &w3)
                + BigInt::from(cell.vr) * (-2 * &t3 + 3 * &t2 * &w))
            + BigInt::from(cell.ml) * (&t3 - 2 * &t2 * &w + &t * &w2)
            + BigInt::from(cell.mr) * (&t3 - &t2 * &w);
        let den = BigInt::from(1i64 << H) * &w3;
        n.div_mod_floor(&den)
    };
    assert_eq!(y.to_i64().unwrap(), input.y);
    if input.kind == 2 {
        assert!(input.y >= 0);
    }
    let mut v = vec![Fr::ZERO; cols::<P, H, ROUTED>()];
    for (j, x) in [
        cell.kind,
        (index + 1) as i64,
        cell.left,
        cell.vl,
        cell.vr,
        cell.ml,
        cell.mr,
        input.x,
        input.y,
        d,
    ]
    .iter()
    .enumerate()
    {
        v[j] = field(*x);
    }
    if ROUTED != 0 {
        v[1] = field(i64::from(!tail));
        if tail {
            v[2] = field(i64::from(copy_x));
        }
    }
    let left_distance = if tail {
        let capacity = anchor_capacity::<P, H, ROUTED>();
        let anchor = tail_anchors(route.unwrap(), capacity)
            .into_iter()
            .find(|&anchor| (anchor..anchor + capacity).contains(&input.x))
            .unwrap();
        input.x - anchor
    } else {
        input.x - lo
    };
    for ((start, count), value) in groups::<P, H, ROUTED>().into_iter().zip([
        BigInt::from(left_distance),
        BigInt::from(if tail { 0 } else { hi - input.x }),
        BigInt::from(if tail { 0 } else { input.y + bias::<P>() }),
        r,
        BigInt::from(if !tail && input.kind == 2 { input.y } else { 0 }),
    ]) {
        digits(&mut v, start, count, value);
    }
    v
}
#[derive(Clone)]
struct Hermite<const P: usize, const H: usize, const ROUTED: u8> {
    table: Vec<Cell>,
    rows: Vec<Option<Vec<Fr>>>,
}
#[derive(Clone, Debug)]
struct Config {
    q: Selector,
    a: Vec<Column<Advice>>,
    tab: [Vec<TableColumn>; 2],
    digit: TableColumn,
    public: [Column<Instance>; 3],
}
impl<const P: usize, const H: usize, const ROUTED: u8> Circuit<Fr> for Hermite<P, H, ROUTED> {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        Self {
            table: self.table.clone(),
            rows: vec![None; self.rows.len()],
        }
    }
    fn configure(m: &mut ConstraintSystem<Fr>) -> Config {
        let q = m.complex_selector();
        let a: Vec<_> = (0..cols::<P, H, ROUTED>())
            .map(|_| m.advice_column())
            .collect();
        let tab: [Vec<_>; 2] =
            std::array::from_fn(|_| (0..8).map(|_| m.lookup_table_column()).collect());
        let digit = m.lookup_table_column();
        let public = std::array::from_fn(|_| m.instance_column());
        for j in [0, 7, 8] {
            m.enable_equality(a[j]);
        }
        for p in public {
            m.enable_equality(p);
        }
        let g = groups::<P, H, ROUTED>();
        for (kind, table) in [(1, &tab[0]), (2, &tab[1])] {
            m.lookup("coefficient or companion tail anchor", |m| {
                let q = m.query_selector(q);
                let tag = m.query_advice(a[0], Rotation::cur());
                let active = if kind == 1 { c(2) - tag } else { tag - c(1) };
                let own = q.clone() * active.clone();
                let mut short_distances = [c(0), c(0)];
                if ROUTED == 1 {
                    for (sum, (start, len)) in short_distances.iter_mut().zip(g.iter()) {
                        for i in 0..*len {
                            *sum = sum.clone()
                                + m.query_advice(a[start + i], Rotation::cur())
                                    * Expression::Constant(pow2(4 * i));
                        }
                    }
                }
                let mut values = vec![own.clone()];
                for j in 0..7 {
                    let mut val = m.query_advice(a[j], Rotation::cur());
                    if ROUTED == 1 && j == 1 {
                        let t = m.query_advice(a[9], Rotation::cur());
                        let trim_left = t.clone() - short_distances[0].clone();
                        let trim_right = c(1 << (P - H)) - t - short_distances[1].clone();
                        val = val * (c(1) + c(2) * trim_left + c(4) * trim_right);
                    }
                    values.push(own.clone() * val);
                }
                if ROUTED == 1 {
                    let tail = c(1) - m.query_advice(a[1], Rotation::cur());
                    let companion = q * (c(1) - active) * tail;
                    let anchor = m.query_advice(a[7], Rotation::cur()) - short_distances[0].clone();
                    // This table serves the opposite function only on tail rows.
                    // Own records have tag 1. Companion anchors have tag 2.
                    for (index, val) in [
                        c(2),
                        c(3 - kind),
                        m.query_advice(a[2], Rotation::cur()),
                        anchor,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        values[index] = values[index].clone() + companion.clone() * val;
                    }
                }
                values.into_iter().zip(table.iter().copied()).collect()
            });
        }
        let last_rem = g[3].0 + g[3].1 - 1;
        let unused = 4 * g[3].1 - (3 * P - 2 * H);
        for (j, col) in a.iter().enumerate().skip(groups::<P, H, ROUTED>()[0].0) {
            m.lookup("four-bit digit with exact top remainder bound", |m| {
                let factor = if j == last_rem { 1i64 << unused } else { 1 };
                vec![(
                    m.query_selector(q) * m.query_advice(*col, Rotation::cur()) * c(factor),
                    digit,
                )]
            });
        }
        // When the high digit was scaled in its lookup, also bind the raw digit.
        // The intersection of both memberships enforces its exact integer range.
        if unused > 0 {
            m.lookup("unscaled high remainder digit", |meta| {
                let high = meta.query_advice(a[last_rem], Rotation::cur());
                vec![(meta.query_selector(q) * high, digit)]
            });
        }
        m.create_gate("bounded exact Hermite integer equation", |m| {
            let q = m.query_selector(q);
            let v: Vec<_> = a
                .iter()
                .map(|col| m.query_advice(*col, Rotation::cur()))
                .collect();
            let g: Vec<_> = groups::<P, H, ROUTED>()
                .into_iter()
                .map(|(start, n)| {
                    (0..n).fold(c(0), |sum, i| {
                        sum + v[start + i].clone() * Expression::Constant(pow2(4 * i))
                    })
                })
                .collect();
            let w = c(1i64 << (P - H));
            let w2 = w.clone() * w.clone();
            let w3 = w2.clone() * w.clone();
            // Offset for hot interpolation; exactly zero on tails.
            let t = v[9].clone();
            let t2 = t.clone() * t.clone();
            let t3 = t2.clone() * t.clone();
            let hd = c(1i64 << H);
            let n = hd.clone()
                * (v[3].clone() * (c(2) * t3.clone() - c(3) * t2.clone() * w.clone() + w3.clone())
                    + v[4].clone() * (-c(2) * t3.clone() + c(3) * t2.clone() * w.clone()))
                + v[5].clone() * (t3.clone() - c(2) * t2.clone() * w.clone() + t.clone() * w2)
                + v[6].clone() * (t3 - t2 * w.clone());
            // On identity rows the fixed table supplies zero polynomial coefficients
            // and the hot remainder is disabled. The equation forces exactly y=x.
            // Zero tails use copy_x=0 and the same zero coefficients, forcing y=0.
            let quotient = if ROUTED != 0 {
                v[8].clone() - (c(1) - v[1].clone()) * v[2].clone() * v[7].clone()
            } else {
                v[8].clone()
            };
            let mut equations = vec![
                (v[0].clone() - c(1)) * (v[0].clone() - c(2)),
                (if ROUTED == 1 { v[1].clone() } else { c(1) })
                    * (g[2].clone() - v[8].clone() - c(bias::<P>())),
                n - quotient * hd * w3
                    - (if ROUTED == 1 { v[1].clone() } else { c(1) }) * g[3].clone(),
                (if ROUTED == 1 { v[1].clone() } else { c(1) })
                    * (v[0].clone() - c(1))
                    * (g[4].clone() - v[8].clone()),
            ];
            if ROUTED == 0 {
                equations.extend([
                    v[7].clone() - v[2].clone() - t.clone(),
                    g[0].clone() - t.clone(),
                    g[1].clone() + t.clone() - w.clone(),
                ]);
            }
            if ROUTED == 1 {
                let tail = c(1) - v[1].clone();
                let hot = v[1].clone();
                equations.push(hot.clone() * (hot.clone() - c(1)));
                // Hot cells can trim either endpoint by one tick. Pin exact
                // endpoint ownership in the existing descriptor tag.
                let trim_left = t.clone() - g[0].clone();
                let trim_right = w - t - g[1].clone();
                for trim in [trim_left.clone(), trim_right.clone()] {
                    equations.push(hot.clone() * trim.clone() * (trim - c(1)));
                }
                equations.push(v[9].clone() - hot * (v[7].clone() - v[2].clone()));
                // Every other digit is in 0..15. A single zero sum forces them
                // all to zero on tails (the sum is far below the field modulus).
                let all_unused = groups::<P, H, ROUTED>()
                    .into_iter()
                    .skip(1)
                    .flat_map(|(start, len)| start..start + len)
                    .fold(c(0), |sum, i| sum + v[i].clone());
                equations.push(tail * all_unused);
            }
            equations
                .into_iter()
                .map(|v| q.clone() * v)
                .collect::<Vec<_>>()
        });
        Config {
            q,
            a,
            tab,
            digit,
            public,
        }
    }
    fn synthesize(&self, c: Config, mut l: impl Layouter<Fr>) -> Result<(), Error> {
        for (kind, table) in [(1, &c.tab[0]), (2, &c.tab[1])] {
            l.assign_table(
                || "independent endpoint slope table",
                |mut t| {
                    for col in table {
                        t.assign_cell(|| "disabled", *col, 0, || Value::known(Fr::ZERO))?;
                    }
                    let mut j = 1;
                    for (i, r) in self
                        .table
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| r.kind == kind)
                    {
                        for (col, v) in table.iter().zip([
                            1,
                            r.kind,
                            if ROUTED == 1 {
                                let z = r.route.as_ref().unwrap();
                                if z.tail {
                                    0
                                } else {
                                    1 + 2 * (z.lo - r.left) + 4 * (r.left + (1 << (P - H)) - z.hi)
                                }
                            } else {
                                (i + 1) as i64
                            },
                            if ROUTED == 1 && r.route.as_ref().unwrap().tail {
                                i64::from(r.route.as_ref().unwrap().identity)
                            } else {
                                r.left
                            },
                            r.vl,
                            r.vr,
                            r.ml,
                            r.mr,
                        ]) {
                            t.assign_cell(|| "fixed tuple", *col, j, || Value::known(field(v)))?;
                        }
                        j += 1;
                    }
                    if ROUTED == 1 {
                        for cell in self.table.iter().filter(|r| r.kind != kind) {
                            if let Some(route) = cell.route.as_ref().filter(|r| r.tail) {
                                for anchor in tail_anchors(route, anchor_capacity::<P, H, ROUTED>())
                                {
                                    let record = [
                                        2,
                                        cell.kind,
                                        i64::from(route.identity),
                                        anchor,
                                        0,
                                        0,
                                        0,
                                        0,
                                    ];
                                    for (col, val) in table.iter().zip(record) {
                                        t.assign_cell(
                                            || "fixed anchor record",
                                            *col,
                                            j,
                                            || Value::known(field(val)),
                                        )?;
                                    }
                                    j += 1;
                                }
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        }
        l.assign_table(
            || "range 0..15",
            |mut t| {
                for i in 0..16 {
                    t.assign_cell(|| "digit", c.digit, i, || Value::known(Fr::from(i as u64)))?;
                }
                Ok(())
            },
        )?;
        let cells = l.assign_region(
            || "operations",
            |mut r| {
                let mut cells = Vec::new();
                for (i, row) in self.rows.iter().enumerate() {
                    c.q.enable(&mut r, i)?;
                    let mut public = Vec::new();
                    for j in 0..c.a.len() {
                        let val = row
                            .as_ref()
                            .map(|v| Value::known(v[j]))
                            .unwrap_or(Value::unknown());
                        let cell = r.assign_advice(|| "value", c.a[j], i, || val)?;
                        if [0, 7, 8].contains(&j) {
                            public.push(cell.cell());
                        }
                    }
                    cells.push(public);
                }
                Ok(cells)
            },
        )?;
        for (i, row) in cells.iter().enumerate() {
            for j in 0..3 {
                l.constrain_instance(row[j], c.public[j], i)?;
            }
        }
        Ok(())
    }
}
fn public(rows: &[Input]) -> Vec<Vec<Fr>> {
    vec![
        rows.iter().map(|r| field(r.kind)).collect(),
        rows.iter().map(|r| field(r.x)).collect(),
        rows.iter().map(|r| field(r.y)).collect(),
    ]
}
fn circuit<const P: usize, const H: usize, const ROUTED: u8>(
    case: &Case,
    rows: &[Input],
) -> Hermite<P, H, ROUTED> {
    Hermite {
        table: case.cells.clone(),
        rows: rows
            .iter()
            .map(|r| Some(make_row::<P, H, ROUTED>(&case.cells, r)))
            .collect(),
    }
}
fn k_for<const P: usize, const H: usize, const ROUTED: u8>(c: &Hermite<P, H, ROUTED>) -> u32 {
    let [gelu_anchors, exp_anchors] = anchor_counts(&c.table, anchor_capacity::<P, H, ROUTED>());
    let gelu_rows = c.table.iter().filter(|cell| cell.kind == 1).count();
    let exp_rows = c.table.len() - gelu_rows;
    let table_height = (gelu_rows + exp_anchors).max(exp_rows + gelu_anchors) + 1;
    (table_height.max(c.rows.len()).max(16) + 64)
        .next_power_of_two()
        .trailing_zeros()
}
fn verify(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    bytes: &[u8],
    p: &[Vec<Fr>],
) -> Result<(), Error> {
    let inst: Vec<_> = p.iter().map(|v| v.as_slice()).collect();
    let mut reader = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(bytes);
    verify_proof::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<'_, Bn256>,
        Challenge255<G1Affine>,
        Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
        SingleStrategy<'_, Bn256>,
    >(
        params,
        vk,
        SingleStrategy::new(params),
        &[inst.as_slice()],
        &mut reader,
    )
}
#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn rss() -> u64 {
    unsafe {
        let mut i: libc::mach_task_basic_info_data_t = std::mem::zeroed();
        let mut n = libc::MACH_TASK_BASIC_INFO_COUNT;
        assert_eq!(
            libc::task_info(
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                &mut i as *mut _ as *mut libc::integer_t,
                &mut n
            ),
            0
        );
        i.resident_size
    }
}
#[cfg(not(target_os = "macos"))]
fn rss() -> u64 {
    let s = fs::read_to_string("/proc/self/status").unwrap();
    s.lines()
        .find(|s| s.starts_with("VmRSS:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
}
fn save(path: impl AsRef<Path>, v: &serde_json::Value) {
    fs::write(path, serde_json::to_vec_pretty(v).unwrap()).unwrap();
}

fn run<const P: usize, const H: usize, const ROUTED: u8>(
    args: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let action = &args[1];
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    let out = Path::new(&args[3]);
    let params_path = Path::new(&args[4]);
    assert_eq!((case.power, case.shift), (P, H));
    assert!([(18, 1), (22, 2)].contains(&(P, H)));
    let a = 1i64 << P;
    let s = 1i64 << (P - H);
    for kind in [1, 2] {
        let rows: Vec<_> = case.cells.iter().filter(|r| r.kind == kind).collect();
        assert!(!rows.is_empty());
        for r in &rows {
            assert!(r.left.unsigned_abs() <= 256 * a as u64);
            assert!(r.vl.unsigned_abs() <= 64 * a as u64 && r.vr.unsigned_abs() <= 64 * a as u64);
            assert!(r.ml.unsigned_abs() < 2 * a as u64 && r.mr.unsigned_abs() < 2 * a as u64);
        }
        if ROUTED != 0 {
            for r in &rows {
                let route = r.route.as_ref().unwrap();
                assert!(
                    route.lo <= route.hi && route.lo.abs() <= 256 * a && route.hi.abs() <= 256 * a
                );
                if route.tail {
                    let expected = match (kind, route.identity) {
                        (1, false) => (-64 * a, -cutoff::<P>() * a),
                        (1, true) => (cutoff::<P>() * a, 64 * a),
                        (2, false) => (-111 * a, -8 * a - 1),
                        _ => unreachable!(),
                    };
                    assert_eq!((route.lo, route.hi), expected);
                    assert_eq!([r.vl, r.vr, r.ml, r.mr], [0; 4]);
                    assert!(!route.identity || kind == 1);
                } else {
                    assert!(
                        !route.identity
                            && [0, 1].contains(&(route.lo - r.left))
                            && [0, 1].contains(&(r.left + s - route.hi))
                    );
                }
            }
            for pair in rows.windows(2) {
                assert_eq!(
                    pair[0].route.as_ref().unwrap().hi + 1,
                    pair[1].route.as_ref().unwrap().lo
                );
            }
            continue;
        }
        for pair in rows.windows(2) {
            assert_eq!(pair[0].left + s, pair[1].left);
            assert_eq!(pair[0].vr, pair[1].vl);
            assert_eq!(pair[0].mr, pair[1].ml);
        }
    }
    assert!(case.cells.iter().all(|r| [1, 2].contains(&r.kind)));
    // Exact bounded offset/output and 3P-2H remainder bits imply equation
    // difference <2^130 < BN254 Fr; no modular wrap can fake integer division.
    if action == "verify" {
        let p: Vec<Input> = serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(params_path)?,
            SerdeFormat::Processed,
        )?;
        let vk = VerifyingKey::<G1Affine>::read::<_, Hermite<P, H, ROUTED>>(
            &mut fs::File::open(out.join("vk.bin"))?,
            SerdeFormat::Processed,
        )?;
        for trial in 0..2 {
            verify(
                &params,
                &vk,
                &fs::read(out.join(format!("trial_{trial}.proof")))?,
                &public(&p),
            )?;
        }
        save(
            out.join("independent_verification.json"),
            &json!({"passed":true,"proofs":2,"witness_used":false}),
        );
        return Ok(());
    }
    let circ = circuit::<P, H, ROUTED>(&case, &case.inputs);
    let p = public(&case.inputs);
    let k = k_for(&circ);
    if action == "check" {
        fs::create_dir(out)?;
        MockProver::run(k, &circ, p.clone())?.assert_satisfied();
        let bc = circuit::<P, H, ROUTED>(&case, &case.boundaries);
        MockProver::run(k_for(&bc), &bc, public(&case.boundaries))?.assert_satisfied();
        let mut rejected = Vec::new();
        for kind in [1, 2] {
            let input = case
                .inputs
                .iter()
                .find(|r| {
                    r.kind == kind
                        && (ROUTED == 0
                            || case.cells.iter().any(|c| {
                                c.kind == kind
                                    && c.route
                                        .as_ref()
                                        .is_some_and(|z| !z.tail && (z.lo..=z.hi).contains(&r.x))
                            }))
                })
                .unwrap()
                .clone();
            let tiny = circuit::<P, H, ROUTED>(&case, &[input.clone()]);
            let tp = public(&[input]);
            let tk = k_for(&tiny);
            let g = groups::<P, H, ROUTED>();
            for (name, col) in [
                ("index", 1),
                ("left", 2),
                ("value_left", 3),
                ("value_right", 4),
                ("slope_left", 5),
                ("slope_right", 6),
                ("input", 7),
                ("output", 8),
                ("offset", 9),
                ("offset_digit", g[0].0),
                ("gap", g[1].0),
                ("output_digit", g[2].0),
                ("remainder", g[3].0),
            ] {
                let mut bad = tiny.clone();
                bad.rows[0].as_mut().unwrap()[col] += Fr::ONE;
                assert!(
                    MockProver::run(tk, &bad, tp.clone())?.verify().is_err(),
                    "accepted {name}"
                );
                rejected.push(format!("kind{kind}_{name}"));
            }
            let mut bad = tiny.clone();
            bad.rows[0].as_mut().unwrap()[g[0].0] = Fr::from(2).invert().unwrap();
            assert!(MockProver::run(tk, &bad, tp.clone())?.verify().is_err());
            rejected.push(format!("kind{kind}_fractional_digit"));
            let mut bad = tiny.clone();
            let v = bad.rows[0].as_mut().unwrap();
            v[g[0].0] += Fr::from(16);
            v[g[0].0 + 1] -= Fr::ONE;
            assert!(MockProver::run(tk, &bad, tp.clone())?.verify().is_err());
            rejected.push(format!("kind{kind}_illegal_digit_same_integer"));
            // y+1,r-D preserves the exact integer equation but must fail the range.
            let mut bad = tiny.clone();
            let v = bad.rows[0].as_mut().unwrap();
            v[8] += Fr::ONE;
            v[g[2].0] += Fr::ONE;
            if kind == 2 {
                v[g[4].0] += Fr::ONE;
            }
            v[g[3].0] -= pow2(3 * P - 2 * H);
            let mut pp = tp.clone();
            pp[2][0] += Fr::ONE;
            assert!(MockProver::run(tk, &bad, pp)?.verify().is_err());
            rejected.push(format!("kind{kind}_wrong_quotient_negative_remainder"));
            // y-1,r+D also preserves the equation. Test the EXACT high-digit bound,
            // including the 2 unused bits in the p22/h.25 final four-bit digit.
            let mut bad = tiny.clone();
            let v = bad.rows[0].as_mut().unwrap();
            v[8] -= Fr::ONE;
            v[g[2].0] -= Fr::ONE;
            if kind == 2 {
                v[g[4].0] -= Fr::ONE;
            }
            v[g[3].0 + g[3].1 - 1] += pow2((3 * P - 2 * H) - 4 * (g[3].1 - 1));
            let mut pp = tp.clone();
            pp[2][0] -= Fr::ONE;
            assert!(MockProver::run(tk, &bad, pp)?.verify().is_err());
            rejected.push(format!(
                "kind{kind}_wrong_quotient_remainder_plus_denominator"
            ));
        }
        if ROUTED != 0 {
            let gs = groups::<P, H, ROUTED>();
            for row in circ
                .rows
                .iter()
                .chain(bc.rows.iter())
                .flatten()
                .filter(|v| v[1] == Fr::ZERO)
            {
                assert_eq!(row[9], Fr::ZERO);
                assert!(row[gs[1].0..].iter().all(|value| *value == Fr::ZERO));
            }
            for descriptor in case.cells.iter().filter(|c| c.route.as_ref().unwrap().tail) {
                let route = descriptor.route.as_ref().unwrap();
                // Forge x, y and a matching short distance at each illegal adjacent tick.
                // A forged anchor one tick outside the permitted set must be rejected by the lookup.
                for (inside, outside) in [(route.lo, route.lo - 1), (route.hi, route.hi + 1)] {
                    let input = Input {
                        kind: descriptor.kind,
                        x: inside,
                        y: if route.identity { inside } else { 0 },
                    };
                    let other = Input {
                        kind: input.kind,
                        x: outside,
                        y: if route.identity { outside } else { 0 },
                    };
                    let mut tiny = circuit::<P, H, ROUTED>(&case, &[input]);
                    let row = tiny.rows[0].as_mut().unwrap();
                    row[7] = field(outside);
                    row[8] = field(other.y);
                    assert!(MockProver::run(k_for(&tiny), &tiny, public(&[other]))?
                        .verify()
                        .is_err());
                    rejected.push(format!(
                        "invalid tail crossing kind {} x {}",
                        descriptor.kind, outside
                    ));
                }
                // Roll the short distance around its endpoint. The resulting
                // x-d is not an authorized anchor in this tail.
                let capacity = anchor_capacity::<P, H, ROUTED>();
                for (x, wrong_d) in [(route.lo - 1, capacity - 1), (route.hi + 1, 0)] {
                    let input = Input {
                        kind: descriptor.kind,
                        x: route.lo,
                        y: if route.identity { route.lo } else { 0 },
                    };
                    let mut bad = circuit::<P, H, ROUTED>(&case, &[input]);
                    let row = bad.rows[0].as_mut().unwrap();
                    let y = if route.identity { x } else { 0 };
                    row[7] = field(x);
                    row[8] = field(y);
                    let groups = groups::<P, H, ROUTED>();
                    digits(row, groups[0].0, groups[0].1, wrong_d.into());
                    let claimed = Input {
                        kind: descriptor.kind,
                        x,
                        y,
                    };
                    assert!(MockProver::run(k_for(&bad), &bad, public(&[claimed]))?
                        .verify()
                        .is_err());
                    rejected.push(format!("wrapped offset kind {} x {}", descriptor.kind, x));
                }
                // A left GELU anchor with a right-tail rule (and conversely)
                // passes the descriptor and matches x=a+d. Only the keyed position lookup rejects it.
                if descriptor.kind == 1 {
                    let x = route.lo;
                    let original = Input {
                        kind: 1,
                        x,
                        y: if route.identity { x } else { 0 },
                    };
                    let claimed = Input {
                        kind: 1,
                        x,
                        y: if route.identity { 0 } else { x },
                    };
                    let mut bad = circuit::<P, H, ROUTED>(&case, &[original]);
                    let row = bad.rows[0].as_mut().unwrap();
                    row[2] = field(i64::from(!route.identity));
                    row[8] = field(claimed.y);
                    assert!(MockProver::run(k_for(&bad), &bad, public(&[claimed]))?
                        .verify()
                        .is_err());
                    rejected.push(format!("opposite GELU tail output rule for anchor {}", x));
                }
                if descriptor.kind == 2 {
                    // -111 is outside GELU; both functions have a zero-output descriptor.
                    let input = Input {
                        kind: 2,
                        x: route.lo,
                        y: 0,
                    };
                    let claimed = Input {
                        kind: 1,
                        ..input.clone()
                    };
                    let mut bad = circuit::<P, H, ROUTED>(&case, &[input]);
                    bad.rows[0].as_mut().unwrap()[0] = field(1);
                    assert!(MockProver::run(k_for(&bad), &bad, public(&[claimed]))?
                        .verify()
                        .is_err());
                    rejected.push("exp anchor used with GELU zero-output descriptor".into());
                }
                for x in [route.lo, route.hi] {
                    let input = Input {
                        kind: descriptor.kind,
                        x,
                        y: if route.identity { x } else { 0 },
                    };
                    let tiny = circuit::<P, H, ROUTED>(&case, &[input.clone()]);
                    for (start, _) in gs.iter().skip(1) {
                        let mut forged = tiny.clone();
                        forged.rows[0].as_mut().unwrap()[*start] += Fr::ONE;
                        assert!(
                            MockProver::run(k_for(&tiny), &forged, public(&[input.clone()]))?
                                .verify()
                                .is_err()
                        );
                    }
                    let mut wrong = tiny.clone();
                    wrong.rows[0].as_mut().unwrap()[2] += Fr::ONE;
                    assert!(
                        MockProver::run(k_for(&tiny), &wrong, public(&[input.clone()]))?
                            .verify()
                            .is_err()
                    );
                    let mut bad = tiny.clone();
                    let mut changed = input.clone();
                    changed.y += 1;
                    let row = bad.rows[0].as_mut().unwrap();
                    row[8] += Fr::ONE;
                    assert!(MockProver::run(k_for(&tiny), &bad, public(&[changed]))?
                        .verify()
                        .is_err());
                }
            }
            rejected.push(
                "direct tail outputs and table-bound route flags at all tail edges".to_string(),
            );
        }
        let mut cs = ConstraintSystem::<Fr>::default();
        Hermite::<P, H, ROUTED>::configure(&mut cs);
        save(
            out.join("checks.json"),
            &json!({"passed":true,"k":k,"domain_rows":1usize<<k,"fixed_columns":cs.num_fixed_columns(),"anchor_rows_gelu_exp":anchor_counts(&case.cells,anchor_capacity::<P,H,ROUTED>()),"anchor_window_ticks":anchor_capacity::<P,H,ROUTED>(),"tail_only_offset_digits_nonzero":true,"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"boundaries":case.boundaries.len(),"tampering_rejected":rejected,"integer_equation_bound":"<2^130 < Fr modulus","range_table_rows":16}),
        );
        println!("{} checks passed", case.id);
        return Ok(());
    }
    assert_eq!(action, "bench");
    MockProver::run(k, &circ, p.clone())?.assert_satisfied();
    fs::create_dir(out)?;
    let params =
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?, SerdeFormat::Processed)?;
    assert_eq!(params.k(), k);
    let vk = keygen_vk(&params, &circ.without_witnesses())?;
    let pk = keygen_pk(&params, vk, &circ.without_witnesses())?;
    pk.get_vk().write(
        &mut fs::File::create(out.join("vk.bin"))?,
        SerdeFormat::Processed,
    )?;
    let inst: Vec<_> = p.iter().map(|r| r.as_slice()).collect();
    let mut trials = Vec::new();
    for trial in 0..2 {
        let flag = Arc::new(AtomicBool::new(false));
        let stop = flag.clone();
        let sampler = thread::spawn(move || {
            let mut v = Vec::new();
            while !stop.load(Ordering::Acquire) {
                v.push((Instant::now(), rss()));
                thread::sleep(Duration::from_millis(1));
            }
            v
        });
        let circuits = [circ.clone()];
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
        >(
            &params,
            &pk,
            &circuits,
            &[inst.as_slice()],
            OsRng,
            &mut transcript,
        );
        let proof = transcript.finalize();
        let end = Instant::now();
        let after = rss();
        flag.store(true, Ordering::Release);
        let sampled = sampler.join().unwrap();
        result?;
        let seconds = (end - start).as_secs_f64();
        let mut trace = vec![(0., before)];
        trace.extend(
            sampled
                .into_iter()
                .filter(|(t, _)| *t >= start && *t <= end)
                .map(|(t, v)| ((t - start).as_secs_f64(), v)),
        );
        trace.push((seconds, after));
        let peak = trace.iter().map(|r| r.1).max().unwrap();
        let max_gap = trace.windows(2).map(|w| w[1].0 - w[0].0).fold(0., f64::max);
        verify(&params, pk.get_vk(), &proof, &p)?;
        let mut wrong = p.clone();
        wrong[2][0] += Fr::ONE;
        assert!(verify(&params, pk.get_vk(), &proof, &wrong).is_err());
        let mut corrupt = proof.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        assert!(verify(&params, pk.get_vk(), &corrupt, &p).is_err());
        fs::write(out.join(format!("trial_{trial}.proof")), &proof)?;
        save(out.join(format!("trial_{trial}_rss.json")), &json!(trace));
        trials.push(json!({"warmup":trial==0,"seconds":seconds,"peak_rss_bytes":peak,"before_rss_bytes":before,"max_sampling_gap_seconds":max_gap,"proof_bytes":proof.len(),"verified":true,"corrupt_proof_rejected":true,"wrong_output_rejected":true}));
    }
    save(out.join("public.json"), &json!(case.inputs));
    let mut cs = ConstraintSystem::<Fr>::default();
    Hermite::<P, H, ROUTED>::configure(&mut cs);
    save(
        out.join("timing.json"),
        &json!({"id":case.id,"power":P,"shift":H,"k":k,"domain_rows":1usize<<k,"inputs":case.inputs.len(),"table_rows":case.cells.len(),"anchor_rows_gelu_exp":anchor_counts(&case.cells,anchor_capacity::<P,H,ROUTED>()),"anchor_window_ticks":anchor_capacity::<P,H,ROUTED>(),"gelu_table_rows":case.cells.iter().filter(|r|r.kind==1).count(),"exp_table_rows":case.cells.iter().filter(|r|r.kind==2).count(),"independent_coefficient_tables":2,"fixed_columns":cs.num_fixed_columns(),"range_group_bits":groups::<P,H,ROUTED>().map(|(_,n)|4*n),"exact_remainder_bits":3*P-2*H,"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"trials":trials}),
    );
    println!("{} complete", case.id);
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    match (case.power, case.shift, case.routed, case.tiled_tails) {
        (18, 1, false, false) => run::<18, 1, 0>(&args),
        (22, 2, false, false) => run::<22, 2, 0>(&args),
        (18, 1, true, false) => run::<18, 1, 1>(&args),
        (22, 2, true, false) => run::<22, 2, 1>(&args),
        _ => panic!("unsupported case"),
    }
}
