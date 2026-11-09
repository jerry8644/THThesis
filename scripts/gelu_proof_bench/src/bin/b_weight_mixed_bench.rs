//! Fixed channel partitions: all cubic Hermite, or Hermite + affine proofs.
//! Each trial proves ALL coordinates; mixed trials retain BOTH keys/params.
//! No secret branch and no claim that disabling a selector removes work.
use ff::Field;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{
        create_proof, keygen_pk, keygen_vk, verify_proof, Advice, Circuit, Column,
        ConstraintSystem, Error, Expression, Fixed, Instance, ProvingKey, Selector, TableColumn,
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
const C: i64 = 1 << 40;
const BIAS: i64 = 1 << 47;
const WIDTH: i64 = S / 2;
type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
fn f(x: i64) -> Fr {
    if x < 0 {
        -Fr::from(x.unsigned_abs())
    } else {
        Fr::from(x as u64)
    }
}
fn p2(n: usize) -> Fr {
    Fr::from(2).pow_vartime([n as u64])
}
fn c(x: i64) -> Expression<Fr> {
    Expression::Constant(f(x))
}
fn save(p: impl AsRef<Path>, x: &serde_json::Value) -> AnyResult<()> {
    fs::write(p, serde_json::to_vec_pretty(x)?)?;
    Ok(())
}
fn local_len<const A: bool>() -> usize {
    if A {
        4
    } else {
        3
    }
}
fn rem_len<const A: bool>() -> usize {
    if A {
        3
    } else {
        9
    }
}
fn den_bits<const A: bool>() -> usize {
    8 * rem_len::<A>()
}
fn bytes(x: u128, n: usize) -> Vec<Fr> {
    assert!(x < (1u128 << (8 * n)));
    (0..n)
        .map(|i| Fr::from(((x >> (8 * i)) & 255) as u64))
        .collect()
}
fn join(
    m: &mut halo2_proofs::plonk::VirtualCells<'_, Fr>,
    cols: &[Column<Advice>],
) -> Expression<Fr> {
    cols.iter().enumerate().fold(c(0), |a, (i, col)| {
        a + m.query_advice(*col, Rotation::cur()) * Expression::Constant(p2(8 * i))
    })
}

#[derive(Clone, Deserialize)]
struct Group {
    mode: String,
    indices: Vec<usize>,
    inputs: Vec<i64>,
    expected_outputs: Vec<i64>,
    coefficients: Vec<Vec<i64>>,
}
#[derive(Deserialize)]
struct Case {
    id: String,
    input_scale: i64,
    output_scale: i64,
    input_count: usize,
    scope: Vec<i64>,
    groups: Vec<Group>,
}
#[derive(Clone, Debug)]
struct Row {
    scalars: Vec<Fr>,
    local: Vec<Fr>,
    yb: Vec<Fr>,
    remainder: Vec<Fr>,
    y: i64,
}
fn evaluate<const A: bool>(g: &Group, row: usize, x: i64) -> (usize, i64, i64, u128) {
    assert!((-64 * S..=64 * S).contains(&x));
    let j = if A {
        row
    } else {
        ((x + 64 * S) / WIDTH).min(255) as usize
    };
    let t = if A {
        x + 64 * S
    } else {
        x + 64 * S - j as i64 * WIDTH
    };
    let co = &g.coefficients[j];
    let n = if A {
        BigInt::from(co[0]) * x + BigInt::from(co[1]) * S
    } else {
        co.iter().enumerate().fold(BigInt::from(0), |a, (k, v)| {
            a + BigInt::from(*v) * BigInt::from(t).pow(k as u32) * BigInt::from(S).pow(3 - k as u32)
        })
    };
    let (y, r) = n.div_mod_floor(&(BigInt::from(1) << den_bits::<A>()));
    let y = y.to_i64().unwrap();
    assert!((-BIAS..BIAS).contains(&y));
    (j, t, y, r.to_u128().unwrap())
}
fn make_row<const A: bool>(g: &Group, row: usize, x: i64) -> Row {
    let (j, t, y, r) = evaluate::<A>(g, row, x);
    let w = if A { 128 * S } else { WIDTH };
    let e = i64::from(t == w);
    let low = t - e * w;
    let mut scalars = vec![f(x), f(y), f(e)];
    if !A {
        scalars.push(f(j as i64 + 1));
        scalars.extend(g.coefficients[j].iter().map(|v| f(*v)));
    }
    Row {
        scalars,
        local: bytes(low as u128, local_len::<A>()),
        yb: bytes((y + BIAS) as u128, 6),
        remainder: bytes(r, rem_len::<A>()),
        y,
    }
}
#[derive(Clone, Debug)]
struct Config {
    q: Selector,
    s: Vec<Column<Advice>>,
    local: Vec<Column<Advice>>,
    yb: Vec<Column<Advice>>,
    r: Vec<Column<Advice>>,
    coeff: Vec<Column<Fixed>>,
    tuple: Vec<TableColumn>,
    byte: TableColumn,
    short: TableColumn,
    ix: Column<Instance>,
    iy: Column<Instance>,
}
#[derive(Clone, Debug)]
struct Local<const A: bool> {
    coefficients: Vec<Vec<i64>>,
    rows: Vec<Option<Row>>,
}
impl<const A: bool> Circuit<Fr> for Local<A> {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        Self {
            coefficients: self.coefficients.clone(),
            rows: vec![None; self.rows.len()],
        }
    }
    fn configure(m: &mut ConstraintSystem<Fr>) -> Config {
        let q = m.complex_selector();
        let s = (0..if A { 3 } else { 8 })
            .map(|_| m.advice_column())
            .collect::<Vec<_>>();
        let local = (0..local_len::<A>())
            .map(|_| m.advice_column())
            .collect::<Vec<_>>();
        let yb = (0..6).map(|_| m.advice_column()).collect::<Vec<_>>();
        let r = (0..rem_len::<A>())
            .map(|_| m.advice_column())
            .collect::<Vec<_>>();
        let coeff = (0..if A { 2 } else { 0 })
            .map(|_| m.fixed_column())
            .collect::<Vec<_>>();
        let tuple = (0..if A { 0 } else { 6 })
            .map(|_| m.lookup_table_column())
            .collect::<Vec<_>>();
        let byte = m.lookup_table_column();
        let short = m.lookup_table_column();
        let ix = m.instance_column();
        let iy = m.instance_column();
        for col in [s[0], s[1]] {
            m.enable_equality(col);
        }
        m.enable_equality(ix);
        m.enable_equality(iy);
        if !A {
            m.lookup("fixed full Hermite coefficient tuple", |m| {
                let q = m.query_selector(q);
                let mut v = vec![
                    (q.clone(), tuple[0]),
                    (q.clone() * m.query_advice(s[3], Rotation::cur()), tuple[1]),
                ];
                for k in 0..4 {
                    v.push((
                        q.clone() * m.query_advice(s[4 + k], Rotation::cur()),
                        tuple[2 + k],
                    ));
                }
                v
            });
        }
        for (i, col) in local.iter().enumerate() {
            let table = if i + 1 == local.len() { short } else { byte };
            m.lookup("integer local byte", |m| {
                vec![(
                    m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                    table,
                )]
            });
        }
        for col in yb.iter().chain(r.iter()) {
            m.lookup("integer output or remainder byte", |m| {
                vec![(
                    m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                    byte,
                )]
            });
        }
        m.create_gate("exact bounded integer activation", |m| {
            let q = m.query_selector(q);
            let xx = m.query_advice(s[0], Rotation::cur());
            let yy = m.query_advice(s[1], Rotation::cur());
            let e = m.query_advice(s[2], Rotation::cur());
            let low = join(m, &local);
            let ys = join(m, &yb);
            let rem = join(m, &r);
            let w = if A { 128 * S } else { WIDTH };
            let t = low.clone() + e.clone() * c(w);
            let mut constraints = vec![
                e.clone() * (e.clone() - c(1)),
                e.clone() * low,
                ys - yy.clone() - c(BIAS),
            ];
            let numerator = if A {
                constraints.push(xx.clone() + c(64 * S) - t);
                m.query_fixed(coeff[0], Rotation::cur()) * xx
                    + m.query_fixed(coeff[1], Rotation::cur()) * c(S)
            } else {
                let index = m.query_advice(s[3], Rotation::cur());
                constraints.push(xx + c(64 * S) - (index.clone() - c(1)) * c(WIDTH) - t.clone());
                constraints.push(e * (index - c(256)));
                let mut p = m.query_advice(s[7], Rotation::cur());
                for k in (0..3).rev() {
                    p = p * t.clone()
                        + m.query_advice(s[4 + k], Rotation::cur())
                            * Expression::Constant(p2(24 * (3 - k)));
                }
                p
            };
            constraints.push(numerator - yy * Expression::Constant(p2(den_bits::<A>())) - rem);
            constraints
                .into_iter()
                .map(|x| q.clone() * x)
                .collect::<Vec<_>>()
        });
        Config {
            q,
            s,
            local,
            yb,
            r,
            coeff,
            tuple,
            byte,
            short,
            ix,
            iy,
        }
    }
    fn synthesize(&self, c: Config, mut l: impl Layouter<Fr>) -> Result<(), Error> {
        if !A {
            l.assign_table(
                || "fixed Hermite coefficients",
                |mut t| {
                    for col in &c.tuple {
                        t.assign_cell(|| "disabled", *col, 0, || Value::known(Fr::ZERO))?;
                    }
                    for (j, co) in self.coefficients.iter().enumerate() {
                        let vals = std::iter::once(1)
                            .chain(std::iter::once(j as i64 + 1))
                            .chain(co.iter().copied());
                        for (col, v) in c.tuple.iter().zip(vals) {
                            t.assign_cell(|| "coefficient", *col, j + 1, || Value::known(f(v)))?;
                        }
                    }
                    Ok(())
                },
            )?;
        }
        for (col, n) in [(c.byte, 256), (c.short, 128)] {
            l.assign_table(
                || "bounded bytes",
                |mut t| {
                    for i in 0..n {
                        t.assign_cell(|| "byte", col, i, || Value::known(Fr::from(i as u64)))?;
                    }
                    Ok(())
                },
            )?;
        }
        let pairs = l.assign_region(
            || "fixed operation order",
            |mut region| {
                let mut pairs = vec![];
                for (i, row) in self.rows.iter().enumerate() {
                    c.q.enable(&mut region, i)?;
                    if A {
                        for (k, col) in c.coeff.iter().enumerate() {
                            region.assign_fixed(
                                || "fixed channel affine coefficient",
                                *col,
                                i,
                                || Value::known(f(self.coefficients[i][k])),
                            )?;
                        }
                    }
                    let mut scalar_cells = vec![];
                    for (k, col) in c.s.iter().enumerate() {
                        scalar_cells.push(
                            region
                                .assign_advice(
                                    || "scalar",
                                    *col,
                                    i,
                                    || {
                                        row.as_ref()
                                            .map(|r| Value::known(r.scalars[k]))
                                            .unwrap_or(Value::unknown())
                                    },
                                )?
                                .cell(),
                        );
                    }
                    for (cols, which) in [(&c.local, 0), (&c.yb, 1), (&c.r, 2)] {
                        for (k, col) in cols.iter().enumerate() {
                            region.assign_advice(
                                || "range byte",
                                *col,
                                i,
                                || {
                                    row.as_ref()
                                        .map(|r| {
                                            Value::known(match which {
                                                0 => r.local[k],
                                                1 => r.yb[k],
                                                _ => r.remainder[k],
                                            })
                                        })
                                        .unwrap_or(Value::unknown())
                                },
                            )?;
                        }
                    }
                    pairs.push((scalar_cells[0], scalar_cells[1]));
                }
                Ok(pairs)
            },
        )?;
        for (i, (x, y)) in pairs.into_iter().enumerate() {
            l.constrain_instance(x, c.ix, i)?;
            l.constrain_instance(y, c.iy, i)?;
        }
        Ok(())
    }
}
fn minimum_k<const A: bool>(n: usize) -> u32 {
    let mut cs = ConstraintSystem::<Fr>::default();
    Local::<A>::configure(&mut cs);
    (n.max(if A { 256 } else { 257 }) + cs.blinding_factors() + 1)
        .next_power_of_two()
        .trailing_zeros()
}
fn check_bounds<const A: bool>(g: &Group) {
    let modulus = BigInt::parse_bytes(
        b"21888242871839275222246405745257275088548364400416034343698204186575808495617",
        10,
    )
    .unwrap();
    let den = BigInt::from(1) << den_bits::<A>();
    for co in &g.coefficients {
        assert_eq!(co.len(), if A { 2 } else { 4 });
        let n = if A {
            BigInt::from(co[0].unsigned_abs()) * (64 * S) + BigInt::from(co[1].unsigned_abs()) * S
        } else {
            co.iter().enumerate().fold(BigInt::from(0), |a, (k, v)| {
                a + BigInt::from(v.unsigned_abs())
                    * BigInt::from(WIDTH).pow(k as u32)
                    * BigInt::from(S).pow(3 - k as u32)
            })
        };
        assert!(
            n + (BigInt::from(BIAS) + 1) * &den < modulus,
            "integer relation could wrap field"
        );
    }
}
fn circuit<const A: bool>(g: &Group) -> Local<A> {
    assert_eq!(g.mode, if A { "affine" } else { "hermite" });
    assert_eq!(g.inputs.len(), g.expected_outputs.len());
    assert_eq!(g.inputs.len(), g.indices.len());
    assert_eq!(g.coefficients.len(), if A { g.inputs.len() } else { 256 });
    check_bounds::<A>(g);
    let rows = g
        .inputs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let row = make_row::<A>(g, i, *x);
            assert_eq!(
                row.y, g.expected_outputs[i],
                "Python/Rust integer output mismatch"
            );
            Some(row)
        })
        .collect();
    Local {
        coefficients: g.coefficients.clone(),
        rows,
    }
}
fn instances(g: &Group) -> Vec<Vec<Fr>> {
    vec![
        g.inputs.iter().map(|v| f(*v)).collect(),
        g.expected_outputs.iter().map(|v| f(*v)).collect(),
    ]
}
fn mock_accepts<const A: bool>(c: &Local<A>, ix: &[i64], iy: &[i64]) -> bool {
    let inst = vec![
        ix.iter().map(|x| f(*x)).collect(),
        iy.iter().map(|y| f(*y)).collect(),
    ];
    MockProver::run(minimum_k::<A>(ix.len()), c, inst)
        .unwrap()
        .verify()
        .is_ok()
}
fn checks<const A: bool>(g: &Group) -> serde_json::Value {
    let xs = if A {
        vec![-64 * S, -64 * S + 1, -S, -1, 0, 1, S, 64 * S - 1, 64 * S]
    } else {
        (0..=256)
            .flat_map(|j| [-1, 0, 1].into_iter().map(move |d| -64 * S + j * WIDTH + d))
            .filter(|x| (-64 * S..=64 * S).contains(x))
            .collect()
    };
    let mut mini = Group {
        mode: g.mode.clone(),
        indices: (0..xs.len()).collect(),
        inputs: xs.clone(),
        expected_outputs: vec![],
        coefficients: if A {
            (0..xs.len())
                .map(|i| g.coefficients[i % g.coefficients.len()].clone())
                .collect()
        } else {
            g.coefficients.clone()
        },
    };
    mini.expected_outputs = mini
        .inputs
        .iter()
        .enumerate()
        .map(|(i, x)| evaluate::<A>(&mini, i, *x).2)
        .collect();
    let good = circuit::<A>(&mini);
    assert!(mock_accepts(&good, &xs, &mini.expected_outputs));
    let k = minimum_k::<A>(g.inputs.len());
    let full = circuit::<A>(g);
    MockProver::run(k, &full, instances(g))
        .unwrap()
        .assert_satisfied();
    let mut rejects = vec![];
    let mut bad = good.clone();
    let mut public = mini.expected_outputs.clone();
    public[0] += 1;
    let row = bad.rows[0].as_mut().unwrap();
    row.y += 1;
    row.scalars[1] += Fr::ONE;
    row.yb = bytes((row.y + BIAS) as u128, 6);
    assert!(!mock_accepts(&bad, &xs, &public));
    rejects.push("coherent wrong output and public output");
    let mut bad = good.clone();
    bad.rows[0].as_mut().unwrap().remainder[0] += Fr::ONE;
    assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
    rejects.push("wrong remainder");
    let mut bad = good.clone();
    bad.rows[0].as_mut().unwrap().yb[0] += Fr::ONE;
    assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
    rejects.push("wrong output range bytes");
    let mut bad = good.clone();
    bad.rows[0].as_mut().unwrap().local[local_len::<A>() - 1] = Fr::from(128);
    assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
    rejects.push("out of range highest local byte");
    let mut bad = good.clone();
    bad.rows[0].as_mut().unwrap().local[local_len::<A>() - 1] =
        Fr::from(255) * Fr::from(2).invert().unwrap();
    assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
    rejects.push("fractional highest local byte");
    let mut bad = good.clone();
    bad.rows[0].as_mut().unwrap().scalars[2] = Fr::from(2);
    assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
    rejects.push("nonboolean endpoint");
    let mut bad = good.clone();
    let last = bad.rows.len() - 1;
    bad.rows[last].as_mut().unwrap().local[0] = Fr::ONE;
    assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
    rejects.push("endpoint with nonzero local value");
    let mut wrong = xs.clone();
    wrong[0] += 1;
    assert!(!mock_accepts(&good, &wrong, &mini.expected_outputs));
    rejects.push("wrong public input");
    let mut wrong = mini.expected_outputs.clone();
    wrong[0] += 1;
    assert!(!mock_accepts(&good, &xs, &wrong));
    rejects.push("wrong public output");
    if !A {
        let mut bad = good.clone();
        bad.rows[0].as_mut().unwrap().scalars[3] += Fr::ONE;
        assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
        rejects.push("wrong selected cell");
        let mut bad = good.clone();
        bad.rows[0].as_mut().unwrap().scalars[4] += Fr::ONE;
        assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
        rejects.push("wrong table coefficient");
        let mut bad = good.clone();
        bad.rows[0].as_mut().unwrap().scalars[2] = Fr::ONE;
        assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
        rejects.push("endpoint enabled in nonlast cell");
    } else {
        // This is a changed verification key, not a free witness choice; old outputs must fail.
        let mut bad = good.clone();
        bad.coefficients[0][1] += 1;
        assert!(!mock_accepts(&bad, &xs, &mini.expected_outputs));
        rejects.push("changed fixed channel intercept against old outputs");
    }
    // Both exact global endpoints are accepted; one step outside cannot have a bounded witness.
    for (x, low, e) in [(-64 * S - 1, 0, 0), (64 * S + 1, 0, 1)] {
        let mut bad = good.clone();
        let mut public_x = xs.clone();
        public_x[0] = x;
        let row = bad.rows[0].as_mut().unwrap();
        row.scalars[0] = f(x);
        row.scalars[2] = f(e);
        row.local = bytes(low, local_len::<A>());
        assert!(!mock_accepts(&bad, &public_x, &mini.expected_outputs));
    }
    rejects.push("both out of range global inputs");
    let mut cs = ConstraintSystem::<Fr>::default();
    Local::<A>::configure(&mut cs);
    json!({"passed":true,"operations":g.inputs.len(),"boundary_inputs":xs.len(),"rejected":rejects,
        "all_python_rust_integer_outputs_equal":true,"full_batch_mock_satisfied":true,"integer_no_wrap_bound_checked":true,
        "k":k,"domain_rows":1u64<<k,"advice":cs.num_advice_columns(),"fixed_before_selector":cs.num_fixed_columns(),"lookups":cs.lookups().len(),"degree":cs.degree()})
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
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
        assert_eq!(result, 0);
        info.resident_size
    }
}
#[cfg(not(target_os = "macos"))]
fn rss() -> u64 {
    fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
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
struct Sample {
    seconds: f64,
    resident_bytes: u64,
}

struct Ready<const A: bool> {
    params: ParamsKZG<Bn256>,
    pk: ProvingKey<G1Affine>,
    circuit: Local<A>,
    ix: Vec<Fr>,
    iy: Vec<Fr>,
}
impl<const A: bool> Ready<A> {
    fn new(g: &Group, params_dir: &Path, out: &Path) -> AnyResult<Self> {
        let circuit = circuit::<A>(g);
        let k = minimum_k::<A>(g.inputs.len());
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(params_dir.join(format!("k{k}.bin")))?,
            SerdeFormat::Processed,
        )?;
        assert_eq!(params.k(), k);
        let start = Instant::now();
        let empty = circuit.without_witnesses();
        let vk = keygen_vk(&params, &empty)?;
        let pk = keygen_pk(&params, vk, &empty)?;
        let mode = if A { "affine" } else { "hermite" };
        pk.get_vk().write(
            &mut fs::File::create(out.join(format!("{mode}.vk")))?,
            SerdeFormat::Processed,
        )?;
        let mut cs = ConstraintSystem::<Fr>::default();
        Local::<A>::configure(&mut cs);
        save(
            out.join(format!("{mode}_layout.json")),
            &json!({"k":k,"domain_rows":1u64<<k,"operations":g.inputs.len(),"advice":cs.num_advice_columns(),"fixed":pk.get_vk().cs().num_fixed_columns(),"lookups":cs.lookups().len(),"degree":cs.degree(),"keygen_seconds":start.elapsed().as_secs_f64(),"input_and_output_are_public":true}),
        )?;
        Ok(Self {
            params,
            pk,
            circuit,
            ix: g.inputs.iter().map(|x| f(*x)).collect(),
            iy: g.expected_outputs.iter().map(|y| f(*y)).collect(),
        })
    }
    fn prove(&self) -> AnyResult<(Vec<u8>, f64)> {
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
        let inst: &[&[Fr]] = &[&self.ix, &self.iy];
        let circuits = [self.circuit.clone()];
        let start = Instant::now();
        create_proof::<
            KZGCommitmentScheme<Bn256>,
            ProverSHPLONK<'_, Bn256>,
            Challenge255<G1Affine>,
            _,
            Blake2bWrite<Vec<u8>, G1Affine, Challenge255<G1Affine>>,
            _,
        >(
            &self.params,
            &self.pk,
            &circuits,
            &[inst],
            OsRng,
            &mut transcript,
        )?;
        let proof = transcript.finalize();
        Ok((proof, start.elapsed().as_secs_f64()))
    }
    fn verify(&self, proof: &[u8], wrong_output: bool) -> bool {
        let mut iy = self.iy.clone();
        if wrong_output {
            iy[0] += Fr::ONE;
        }
        let inst: &[&[Fr]] = &[&self.ix, &iy];
        let strategy = SingleStrategy::new(&self.params);
        let mut reader = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(proof);
        verify_proof::<
            KZGCommitmentScheme<Bn256>,
            VerifierSHPLONK<'_, Bn256>,
            Challenge255<G1Affine>,
            Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
            SingleStrategy<'_, Bn256>,
        >(
            &self.params,
            self.pk.get_vk(),
            strategy,
            &[inst],
            &mut reader,
        )
        .is_ok()
    }
}
fn validate_case(case: &Case) {
    assert_eq!(case.input_scale, S);
    assert_eq!(case.output_scale, C);
    assert_eq!(case.input_count, 36864);
    assert_eq!(case.scope, vec![-64, 64]);
    let mut seen = vec![false; case.input_count];
    let mut modes = vec![];
    for g in &case.groups {
        assert!(g.mode == "hermite" || g.mode == "affine");
        assert!(!modes.contains(&g.mode));
        modes.push(g.mode.clone());
        assert!(!g.inputs.is_empty());
        assert_eq!(g.indices.len(), g.inputs.len());
        assert_eq!(g.inputs.len(), g.expected_outputs.len());
        assert!(g.indices.windows(2).all(|v| v[0] < v[1]));
        for i in &g.indices {
            assert!(*i < seen.len());
            assert!(!seen[*i]);
            seen[*i] = true;
        }
    }
    assert!(seen.into_iter().all(|v| v));
    let count = case
        .groups
        .iter()
        .find(|g| g.mode == "affine")
        .map(|g| g.inputs.len())
        .unwrap_or(0);
    assert_eq!(
        count,
        match case.id.as_str() {
            "all_hermite" => 0,
            "lowB_768" => 9216,
            "lowB_1536" => 18432,
            _ => panic!("unexpected fixed case"),
        }
    );
    for layer in 0..12 {
        assert_eq!(
            case.groups
                .iter()
                .filter(|g| g.mode == "affine")
                .flat_map(|g| &g.indices)
                .filter(|i| **i / 3072 == layer)
                .count(),
            count / 12
        );
    }
}
fn execute(case: Case, out: &Path, params_dir: &Path, repeats: usize) -> AnyResult<()> {
    assert_eq!(std::env::var("RAYON_NUM_THREADS").as_deref(), Ok("4"));
    validate_case(&case);
    fs::create_dir(out)?;
    if std::env::var_os("B_WEIGHT_CHECKS_ONLY").is_some() {
        let mut report = vec![];
        for g in &case.groups {
            report.push(if g.mode == "affine" {
                checks::<true>(g)
            } else {
                checks::<false>(g)
            });
        }
        save(
            out.join("checks.json"),
            &json!({"passed":true,"partition_no_missing_or_duplicate":true,"groups":report}),
        )?;
        return Ok(());
    }
    let hg = case.groups.iter().find(|g| g.mode == "hermite").unwrap();
    let h = Ready::<false>::new(hg, params_dir, out)?;
    let a = case
        .groups
        .iter()
        .find(|g| g.mode == "affine")
        .map(|g| Ready::<true>::new(g, params_dir, out))
        .transpose()?;
    let mut records = vec![];
    for trial in 0..=repeats {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let sampler = thread::spawn(move || {
            let mut samples = vec![];
            while !flag.load(Ordering::Acquire) {
                samples.push((Instant::now(), rss()));
                thread::sleep(Duration::from_millis(5));
            }
            samples
        });
        let before = rss();
        let start = Instant::now();
        let (hp, ht) = h.prove()?;
        let ap = if let Some(a) = &a {
            Some(a.prove()?)
        } else {
            None
        };
        let end = Instant::now();
        let after = rss();
        stop.store(true, Ordering::Release);
        let sampled = sampler.join().unwrap();
        let mut trace = vec![Sample {
            seconds: 0.,
            resident_bytes: before,
        }];
        trace.extend(
            sampled
                .into_iter()
                .filter(|(t, _)| *t >= start && *t <= end)
                .map(|(t, r)| Sample {
                    seconds: (t - start).as_secs_f64(),
                    resident_bytes: r,
                }),
        );
        trace.push(Sample {
            seconds: (end - start).as_secs_f64(),
            resident_bytes: after,
        });
        let peak = trace.iter().map(|s| s.resident_bytes).max().unwrap();
        let max_gap = trace
            .windows(2)
            .map(|s| s[1].seconds - s[0].seconds)
            .fold(0f64, f64::max);
        let verify_start = Instant::now();
        assert!(h.verify(&hp, false));
        if let (Some(a), Some((proof, _))) = (&a, &ap) {
            assert!(a.verify(proof, false));
        }
        let vt = verify_start.elapsed().as_secs_f64();
        if trial == 0 {
            let mut corrupt = hp.clone();
            let last = corrupt.len() - 1;
            corrupt[last] ^= 1;
            assert!(!h.verify(&corrupt, false));
            assert!(!h.verify(&hp, true));
            if let (Some(a), Some((proof, _))) = (&a, &ap) {
                let mut corrupt = proof.clone();
                let last = corrupt.len() - 1;
                corrupt[last] ^= 1;
                assert!(!a.verify(&corrupt, false));
                assert!(!a.verify(proof, true));
            }
        }
        let at = ap.as_ref().map(|(_, t)| *t).unwrap_or(0.);
        let proof_bytes = hp.len() + ap.as_ref().map(|(p, _)| p.len()).unwrap_or(0);
        fs::write(out.join(format!("trial_{trial}_hermite.proof")), &hp)?;
        if let Some((proof, _)) = &ap {
            fs::write(out.join(format!("trial_{trial}_affine.proof")), proof)?;
        }
        fs::write(
            out.join(format!("trial_{trial}_memory.json")),
            serde_json::to_vec(&trace)?,
        )?;
        let record = json!({"trial":trial,"warmup":trial==0,"proving_seconds":ht+at,"hermite_proving_seconds":ht,"affine_proving_seconds":at,"sequential_wall_seconds":(end-start).as_secs_f64(),"verify_seconds":vt,"proof_bytes":proof_bytes,"proof_count":if a.is_some(){2}else{1},"verified":true,"peak_proving_resident_bytes":peak,"resident_before_bytes":before,"resident_after_bytes":after,"memory_samples":trace.len(),"max_sampling_gap_seconds":max_gap});
        save(out.join(format!("trial_{trial}.json")), &record)?;
        println!(
            "{} trial {}: {:.6}s, {:.3}MiB, all groups verified",
            case.id,
            trial,
            ht + at,
            peak as f64 / 1048576.
        );
        records.push(record);
    }
    save(
        out.join("results.json"),
        &json!({"case":case.id,"input_count":case.input_count,"trials":records,"partition_no_missing_or_duplicate":true,"memory":"process RSS across both sequential proving calls; both keys, parameters, witnesses resident; excludes setup/keygen time, not allocation-only memory","proof_and_wrong_public_output_tamper_rejected":true,"backend":"PSE Halo2 v0.3.0 BN254 KZG SHPLONK","threads":4}),
    )?;
    Ok(())
}
fn main() -> AnyResult<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() == 3 && args[1] == "params" {
        let dir = Path::new(&args[2]);
        fs::create_dir(dir)?;
        let max = ParamsKZG::<Bn256>::setup(16, OsRng);
        for k in [14, 15, 16] {
            let mut p = max.clone();
            p.downsize(k);
            p.write_custom(
                &mut fs::File::create(dir.join(format!("k{k}.bin")))?,
                SerdeFormat::Processed,
            )?;
        }
        return Ok(());
    }
    assert_eq!(
        args.len(),
        5,
        "usage: b_weight_mixed_bench CASE NEW_OUTPUT PARAMS REPEATS; or params NEW_DIR"
    );
    let case: Case = serde_json::from_slice(&fs::read(&args[1])?)?;
    execute(
        case,
        Path::new(&args[2]),
        Path::new(&args[3]),
        args[4].parse()?,
    )
}
