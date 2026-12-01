//! Single GELU coefficient lookup, shared by the compact and full table.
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
}
#[derive(Clone, Deserialize, Serialize)]
struct Input {
    kind: i64,
    x: i64,
    y: i64,
}
#[derive(Clone, Deserialize)]
struct Case {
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
fn groups<const P: usize, const H: usize>() -> [(usize, usize); 5] {
    let mut at = 10;
    [
        (P - H + 1).div_ceil(4),
        (P - H + 1).div_ceil(4),
        (P + 8).div_ceil(4),
        (3 * P - 2 * H).div_ceil(4),
        0,
    ]
    .map(|n| {
        let g = (at, n);
        at += n;
        g
    })
}
fn cols<const P: usize, const H: usize>() -> usize {
    let g = groups::<P, H>();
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
fn make_row<const P: usize, const H: usize>(cells: &[Cell], input: &Input) -> Vec<Fr> {
    let s = 1i64 << (P - H);
    let cell = cells
        .iter()
        .find(|c| c.kind == input.kind && c.left <= input.x && input.x < c.left + s)
        .expect("input outside fixed table");
    let d = input.x - cell.left;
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
    let (y, r) = n.div_mod_floor(&den);
    assert_eq!(y.to_i64().unwrap(), input.y);
    assert_eq!(input.kind, 1);
    let mut v = vec![Fr::ZERO; cols::<P, H>()];
    for (j, x) in [
        cell.kind,
        cell.left / s + 257,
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
    for ((start, count), value) in groups::<P, H>().into_iter().zip([
        BigInt::from(d),
        BigInt::from(s - d),
        BigInt::from(input.y + bias::<P>()),
        r,
        BigInt::zero(),
    ]) {
        digits(&mut v, start, count, value);
    }
    v
}
#[derive(Clone)]
struct Hermite<const P: usize, const H: usize> {
    table: Vec<Cell>,
    rows: Vec<Option<Vec<Fr>>>,
}
#[derive(Clone, Debug)]
struct Config {
    q: Selector,
    a: Vec<Column<Advice>>,
    tab: Vec<TableColumn>,
    digit: TableColumn,
    public: [Column<Instance>; 3],
}
impl<const P: usize, const H: usize> Circuit<Fr> for Hermite<P, H> {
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
        let a: Vec<_> = (0..cols::<P, H>()).map(|_| m.advice_column()).collect();
        let tab: Vec<_> = (0..8).map(|_| m.lookup_table_column()).collect();
        let digit = m.lookup_table_column();
        let public = std::array::from_fn(|_| m.instance_column());
        for j in [0, 7, 8] {
            m.enable_equality(a[j]);
        }
        for p in public {
            m.enable_equality(p);
        }
        m.lookup("GELU endpoint and slope table", |m| {
            let q = m.query_selector(q);
            let mut pairs = vec![(q.clone(), tab[0])];
            for j in 0..7 {
                pairs.push((
                    q.clone() * m.query_advice(a[j], Rotation::cur()),
                    tab[j + 1],
                ));
            }
            pairs
        });
        let g = groups::<P, H>();
        let last_rem = g[3].0 + g[3].1 - 1;
        let unused = 4 * g[3].1 - (3 * P - 2 * H);
        for (j, col) in a.iter().enumerate().skip(10) {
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
            let g: Vec<_> = groups::<P, H>()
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
            let t = v[9].clone();
            let t2 = t.clone() * t.clone();
            let t3 = t2.clone() * t.clone();
            let hd = c(1i64 << H);
            let n = hd.clone()
                * (v[3].clone() * (c(2) * t3.clone() - c(3) * t2.clone() * w.clone() + w3.clone())
                    + v[4].clone() * (-c(2) * t3.clone() + c(3) * t2.clone() * w.clone()))
                + v[5].clone() * (t3.clone() - c(2) * t2.clone() * w.clone() + t.clone() * w2)
                + v[6].clone() * (t3 - t2 * w.clone());
            vec![
                v[0].clone() - c(1),
                v[7].clone() - v[2].clone() - t.clone(),
                g[0].clone() - t.clone(),
                g[1].clone() + t - w.clone(),
                g[2].clone() - v[8].clone() - c(bias::<P>()),
                n - v[8].clone() * hd * w3 - g[3].clone(),
            ]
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
        let table = &c.tab;
        l.assign_table(
            || "independent endpoint slope table",
            |mut t| {
                for col in table {
                    t.assign_cell(|| "disabled", *col, 0, || Value::known(Fr::ZERO))?;
                }
                let mut j = 1;
                for r in &self.table {
                    for (col, v) in table.iter().zip([
                        1,
                        r.kind,
                        r.left / (1i64 << (P - H)) + 257,
                        r.left,
                        r.vl,
                        r.vr,
                        r.ml,
                        r.mr,
                    ]) {
                        t.assign_cell(|| "fixed tuple", *col, j, || Value::known(field(v)))?;
                    }
                    j += 1;
                }
                Ok(())
            },
        )?;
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
fn circuit<const P: usize, const H: usize>(case: &Case, rows: &[Input]) -> Hermite<P, H> {
    Hermite {
        table: case.cells.clone(),
        rows: rows
            .iter()
            .map(|r| Some(make_row::<P, H>(&case.cells, r)))
            .collect(),
    }
}
fn k_for<const P: usize, const H: usize>(c: &Hermite<P, H>) -> u32 {
    (c.table.len().max(c.rows.len()).max(16) + 64)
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

fn run<const P: usize, const H: usize>(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let action = &args[1];
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    let out = Path::new(&args[3]);
    let params_path = Path::new(&args[4]);
    assert_eq!((case.power, case.shift), (P, H));
    assert!([(18, 1), (22, 2)].contains(&(P, H)));
    let a = 1i64 << P;
    let s = 1i64 << (P - H);
    for kind in [1] {
        let rows: Vec<_> = case.cells.iter().filter(|r| r.kind == kind).collect();
        assert!(!rows.is_empty());
        for r in &rows {
            assert!(r.left.unsigned_abs() <= 256 * a as u64);
            assert!(r.vl.unsigned_abs() <= 64 * a as u64 && r.vr.unsigned_abs() <= 64 * a as u64);
            assert!(r.ml.unsigned_abs() < 2 * a as u64 && r.mr.unsigned_abs() < 2 * a as u64);
        }
        for pair in rows.windows(2) {
            assert!(pair[0].left < pair[1].left);
        }
    }
    assert!(case.cells.iter().all(|r| r.kind == 1 && r.left % s == 0));
    assert!(case
        .inputs
        .iter()
        .chain(&case.boundaries)
        .all(|r| r.kind == 1 && r.x.unsigned_abs() < (6 * a) as u64));
    // Exact bounded offset/output and 3P-2H remainder bits imply equation
    // difference <2^130 < BN254 Fr; no modular wrap can fake integer division.
    if action == "verify" {
        let p: Vec<Input> = serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
        assert_eq!(p.len(), case.inputs.len());
        assert!(p
            .iter()
            .zip(&case.inputs)
            .all(|(x, y)| (x.kind, x.x, x.y) == (y.kind, y.x, y.y)));
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(params_path)?,
            SerdeFormat::Processed,
        )?;
        let vk = VerifyingKey::<G1Affine>::read::<_, Hermite<P, H>>(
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
    let circ = circuit::<P, H>(&case, &case.inputs);
    let p = public(&case.inputs);
    let k = k_for(&circ);
    if action == "check" {
        fs::create_dir(out)?;
        MockProver::run(k, &circ, p.clone())?.assert_satisfied();
        let bc = circuit::<P, H>(&case, &case.boundaries);
        MockProver::run(k_for(&bc), &bc, public(&case.boundaries))?.assert_satisfied();
        let mut rejected = Vec::new();
        for kind in [1] {
            let input = case.inputs.iter().find(|r| r.kind == kind).unwrap().clone();
            let tiny = circuit::<P, H>(&case, &[input.clone()]);
            let tp = public(&[input]);
            let tk = k_for(&tiny);
            let g = groups::<P, H>();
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
                ("offset_digit", 10),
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
            bad.rows[0].as_mut().unwrap()[10] = Fr::from(2).invert().unwrap();
            assert!(MockProver::run(tk, &bad, tp.clone())?.verify().is_err());
            rejected.push(format!("kind{kind}_fractional_digit"));
            let mut bad = tiny.clone();
            let v = bad.rows[0].as_mut().unwrap();
            v[10] += Fr::from(16);
            v[11] -= Fr::ONE;
            assert!(MockProver::run(tk, &bad, tp.clone())?.verify().is_err());
            rejected.push(format!("kind{kind}_illegal_digit_same_integer"));
            // y+1,r-D preserves the exact integer equation but must fail the range.
            let mut bad = tiny.clone();
            let v = bad.rows[0].as_mut().unwrap();
            v[8] += Fr::ONE;
            v[g[2].0] += Fr::ONE;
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
            v[g[3].0 + g[3].1 - 1] += pow2((3 * P - 2 * H) - 4 * (g[3].1 - 1));
            let mut pp = tp.clone();
            pp[2][0] -= Fr::ONE;
            assert!(MockProver::run(tk, &bad, pp)?.verify().is_err());
            rejected.push(format!(
                "kind{kind}_wrong_quotient_remainder_plus_denominator"
            ));
        }
        let mut cs = ConstraintSystem::<Fr>::default();
        Hermite::<P, H>::configure(&mut cs);
        save(
            out.join("checks.json"),
            &json!({"passed":true,"k":k,"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"boundaries":case.boundaries.len(),"tampering_rejected":rejected,"integer_equation_bound":"<2^130 < Fr modulus","range_table_rows":16}),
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
    Hermite::<P, H>::configure(&mut cs);
    save(
        out.join("timing.json"),
        &json!({"id":case.id,"power":P,"shift":H,"k":k,"domain_rows":1usize<<k,"inputs":case.inputs.len(),"table_rows":case.cells.len(),"gelu_table_rows":case.cells.iter().filter(|r|r.kind==1).count(),"exp_table_rows":case.cells.iter().filter(|r|r.kind==2).count(),"independent_coefficient_tables":1,"fixed_columns":cs.num_fixed_columns(),"range_group_bits":groups::<P,H>().map(|(_,n)|4*n),"exact_remainder_bits":3*P-2*H,"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"trials":trials}),
    );
    println!("{} complete", case.id);
    Ok(())
}

// Driver only. Circuit and arithmetic are copied verbatim from the verified central benchmark.
fn process_peak_rss() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        #[cfg(target_os="macos")] { usage.ru_maxrss as u64 }
        #[cfg(not(target_os="macos"))] { usage.ru_maxrss as u64 * 1024 }
    }
}
fn chunk(inputs: &[Input], start: usize, batch: usize) -> Vec<Input> {
    let mut v=inputs[start..inputs.len().min(start+batch)].to_vec();
    let pad=v.last().unwrap().clone(); v.resize(batch,pad); v
}
fn stream(args: &[String]) -> Result<(),Box<dyn std::error::Error>> {
    const P:usize=22; const H:usize=2;
    if args[1]=="prepare" {
        let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&args[2])?,SerdeFormat::Processed)?;
        let out=Path::new(&args[3]);fs::create_dir(out)?;
        for k in [8,10,15] {let mut small=params.clone();small.downsize(k);small.write_custom(&mut fs::File::create(out.join(format!("k{k}.bin")))?,SerdeFormat::Processed)?;}
        return Ok(());
    }
    if args[1]=="verify_stream" {
        let out=Path::new(&args[2]);let m:serde_json::Value=serde_json::from_slice(&fs::read(out.join("timing.json"))?)?;
        let all:Vec<Input>=serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
        assert_eq!(all.len(),m["inputs"].as_u64().unwrap() as usize);
        let batch=m["batch_size"].as_u64().unwrap() as usize;
        let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(m["params_path"].as_str().unwrap())?,SerdeFormat::Processed)?;
        let vk=VerifyingKey::<G1Affine>::read::<_,Hermite<P,H>>(&mut fs::File::open(out.join("vk.bin"))?,SerdeFormat::Processed)?;
        verify(&params,&vk,&fs::read(out.join("warmup.proof"))?,&public(&chunk(&all,0,batch)))?;
        let mut checks=Vec::new();let mut elapsed=0.;let mut bytes=0;
        for (i,offset) in (0..all.len()).step_by(batch).enumerate(){
            let p=public(&chunk(&all,offset,batch));let proof=fs::read(out.join(format!("batch_{i:05}.proof")))?;
            let now=Instant::now();verify(&params,&vk,&proof,&p)?;elapsed+=now.elapsed().as_secs_f64();
            let mut wrong=p.clone();wrong[2][0]+=Fr::ONE;assert!(verify(&params,&vk,&proof,&wrong).is_err());
            bytes+=proof.len();checks.push(json!({"batch":i,"verified":true,"wrong_output_rejected":true}));
        }
        assert_eq!(bytes,m["total_proof_bytes"].as_u64().unwrap() as usize);
        assert_eq!(checks.len(),m["formal_proofs"].as_u64().unwrap() as usize);
        save(out.join("independent_verification.json"),&json!({"passed":true,"warmup_verified":true,"loaded_witness":false,"formal_proofs":checks.len(),"valid_verify_seconds":elapsed,"checks":checks}));
        println!("verified {} proofs and warmup",checks.len());return Ok(());
    }
    assert_eq!(args[1],"stream");assert_eq!(args.len(),6);
    let case:Case=serde_json::from_slice(&fs::read(&args[2])?)?;
    assert_eq!((case.power,case.shift),(P,H));assert_eq!(case.inputs.len(),30000);
    assert!(case.inputs.iter().all(|r|r.kind==1&&r.x.unsigned_abs()<(6u64<<P)));
    assert!(case.cells.len()==50||case.cells.len()==512);
    let out=Path::new(&args[3]);fs::create_dir(out)?;
    let batch:usize=args[5].parse()?;assert!(batch==192||batch==30000);
    let shape=Hermite::<P,H>{table:case.cells.clone(),rows:vec![None;batch]};let k=k_for(&shape);
    let path=fs::canonicalize(Path::new(&args[4]).join(format!("k{k}.bin")))?;
    let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&path)?,SerdeFormat::Processed)?;assert_eq!(params.k(),k);
    let now=Instant::now();let vk=keygen_vk(&params,&shape)?;let pk=keygen_pk(&params,vk,&shape)?;let keygen_seconds=now.elapsed().as_secs_f64();
    pk.get_vk().write(&mut fs::File::create(out.join("vk.bin"))?,SerdeFormat::Processed)?;
    save(out.join("public.json"),&json!(case.inputs));
    let make_proof=|values:&[Input]|->Result<(Vec<u8>,f64),Box<dyn std::error::Error>>{
        let circ=circuit::<P,H>(&case,values);let p=public(values);let inst:Vec<_>=p.iter().map(|v|v.as_slice()).collect();let circuits=[circ];
        let mut transcript=Blake2bWrite::<_,G1Affine,Challenge255<G1Affine>>::init(vec![]);
        let start=Instant::now();
        create_proof::<KZGCommitmentScheme<Bn256>,ProverSHPLONK<'_,Bn256>,Challenge255<G1Affine>,_,Blake2bWrite<Vec<u8>,G1Affine,Challenge255<G1Affine>>,_>(&params,&pk,&circuits,&[inst.as_slice()],OsRng,&mut transcript)?;
        let proof=transcript.finalize();let seconds=start.elapsed().as_secs_f64();Ok((proof,seconds))
    };
    {let (proof,_)=make_proof(&chunk(&case.inputs,0,batch))?;fs::write(out.join("warmup.proof"),proof)?;}
    let stop=Arc::new(AtomicBool::new(false));let flag=stop.clone();
    let sampler=thread::spawn(move||{let mut v=Vec::new();while !flag.load(Ordering::Acquire){v.push((Instant::now(),rss()));thread::sleep(Duration::from_millis(1));}v});
    let before=rss();let begin=Instant::now();let mut total=0.;let mut bytes=0;let mut measurements=Vec::new();
    for (i,offset) in (0..case.inputs.len()).step_by(batch).enumerate(){
        let values=chunk(&case.inputs,offset,batch);let (proof,seconds)=make_proof(&values)?;total+=seconds;bytes+=proof.len();
        fs::write(out.join(format!("batch_{i:05}.proof")),&proof)?;
        measurements.push(json!({"batch":i,"offset":offset,"real_inputs":(case.inputs.len()-offset).min(batch),"proof_seconds":seconds,"proof_bytes":proof.len()}));
    }
    let end=Instant::now();let after=rss();stop.store(true,Ordering::Release);let sampled=sampler.join().unwrap();
    let lifetime_peak=process_peak_rss();let wall=(end-begin).as_secs_f64();let mut trace=vec![(0.,before)];
    trace.extend(sampled.into_iter().filter(|(t,_)|*t>=begin&&*t<=end).map(|(t,m)|((t-begin).as_secs_f64(),m)));trace.push((wall,after));
    let peak=trace.iter().map(|r|r.1).max().unwrap();let gap=trace.windows(2).map(|r|r[1].0-r[0].0).fold(0.,f64::max);
    fs::write(out.join("formal_rss.json"),serde_json::to_vec(&trace)?)?;
    let mut cs=ConstraintSystem::<Fr>::default();Hermite::<P,H>::configure(&mut cs);
    save(out.join("timing.json"),&json!({"id":case.id,"inputs":case.inputs.len(),"batch_size":batch,"formal_proofs":measurements.len(),"padded_inputs":measurements.len()*batch-case.inputs.len(),"table_rows":case.cells.len(),"k":k,"domain_rows":1usize<<k,"advice_columns":cs.num_advice_columns(),"fixed_columns":cs.num_fixed_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"params_path":path,"keygen_seconds":keygen_seconds,"total_prove_seconds":total,"formal_wall_seconds":wall,"peak_rss_bytes":peak,"process_lifetime_peak_rss_bytes":lifetime_peak,"max_sampling_gap_seconds":gap,"total_proof_bytes":bytes,"batches":measurements,"padding_rule":"Repeat final real input, constrained and public; all original real inputs exactly once in order.","timing_scope":"Sum create_proof through finalize across all batches; excludes witness preparation, setup, warmup, writes and verification. formal_wall includes witness preparation, drops, writes and gaps.","memory_scope":"OS process lifetime high-water RSS through end of formal phase, including input/cell/params load, keygen, one-batch warmup and all formal batches. Original inputs, tables, params and keys remain resident. Also retain formal-phase 1ms target sampled RSS. No concurrent batches."}));
    println!("{} batch={} k={} proofs={} prove={:.6}s peak={:.2}MiB",case.id,batch,k,measurements.len(),total,lifetime_peak as f64/1048576.);Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<String>=std::env::args().collect();
    if ["prepare","stream","verify_stream"].contains(&args[1].as_str()){stream(&args)}else{run::<22,2>(&args)}
}
