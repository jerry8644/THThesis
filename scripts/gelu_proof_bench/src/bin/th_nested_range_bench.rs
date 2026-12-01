#![recursion_limit = "256"]
//! Benchmark ordered public GELU claims with a fixed main table and child ranges.
//! The public interface, proving system and benchmark timing follow packed_bounded_table_bench.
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

const BIAS: i64 = 1 << 47;
fn packing_lanes() -> usize {
    let n = std::env::var("PACKING_LANES")
        .unwrap_or_else(|_| "1".to_owned())
        .parse::<usize>()
        .expect("PACKING_LANES must be an integer");
    assert!((1..=256).contains(&n), "PACKING_LANES must be in 1..=256");
    n
}
fn packed_rows(inputs: usize) -> usize {
    (inputs + packing_lanes() - 1) / packing_lanes()
}

// Specialized fixed-table domain: kind=GELU, 0<width<2^17.
// Offset groups <=20 bits (rounded up to a whole digit); den=128*width^3<2^58.
// Keep original signed 48-bit output bound; remainder groups are at least60 bits.
fn groups<const B: usize>() -> [(usize, usize); 5] {
    assert!([1, 2, 4, 8].contains(&B));
    let mut offset = 16;
    [20usize, 20, 48, 60, 60].map(|bits| {
        let n = (bits + B - 1) / B;
        let pair = (offset, n);
        offset += n;
        pair
    })
}
fn columns<const B: usize>() -> usize {
    20 + groups::<B>().iter().map(|(_, n)| n).sum::<usize>()
}
fn assert_table_cap<const B: usize>(cells: &[Cell]) {
    if std::env::var("ALLOW_LARGE_RANGE_TABLE").as_deref() == Ok("1") {
        return;
    }
    for kind in [1, 2] {
        let n = cells.iter().filter(|c| c.kind == kind).count();
        if n > 0 {
            assert!((1usize << B) <= n, "range table exceeds a function table");
        }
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

#[derive(Clone, Deserialize, Serialize)]
struct OutputRange {
    lo: i64,
    hi: i64,
    y: i64,
}
#[derive(Clone, Deserialize, Serialize)]
struct Cell {
    #[serde(default)]
    ranges: Vec<OutputRange>,
    kind: i64,
    left: i64,
    width: i64,
    coefficients: Vec<i64>,
    left_value: i64,
    right_value: i64,
}
#[derive(Clone, Deserialize, Serialize)]
struct Input {
    kind: i64,
    x: i64,
    y: i64,
}
#[derive(Clone, Deserialize, Serialize)]
struct Case {
    id: String,
    cells: Vec<Cell>,
    inputs: Vec<Input>,
    boundary_inputs: Vec<Input>,
}
#[derive(Clone)]
struct Joint<const B: usize> {
    table: Vec<Cell>,
    rows: Vec<Option<Vec<Fr>>>,
}
#[derive(Clone, Debug)]
struct Config {
    lanes: Vec<LaneConfig>,
    tab: Vec<TableColumn>,
    byte: TableColumn,
    child: [TableColumn; 4],
}
#[derive(Clone, Debug)]
struct LaneConfig {
    q: Selector,
    a: Vec<Column<Advice>>,
    public: [Column<Instance>; 3],
}

fn limbs<const B: usize>(values: &mut [Fr], start: usize, count: usize, value: BigInt) {
    assert!(value >= BigInt::zero());
    assert!(value < (BigInt::from(1u64) << (B * count)));
    for i in 0..count {
        values[start + i] = Fr::from(
            ((&value >> (B * i)) & BigInt::from((1u64 << B) - 1))
                .to_u64()
                .unwrap(),
        );
    }
}
fn row<const B: usize>(table: &[Cell], input: &Input) -> Vec<Fr> {
    let (j, c) = table
        .iter()
        .enumerate()
        .find(|(_, c)| c.kind == input.kind && c.left <= input.x && input.x <= c.left + c.width)
        .unwrap();
    let t = input.x - c.left;
    let w = c.width;
    let l = if t == 0 { 1 } else { 0 };
    let r = if t == w { 1 } else { 0 };
    let interior = 1 - l - r;
    let wb = BigInt::from(w);
    let tb = BigInt::from(t);
    let num: BigInt = (0..4)
        .map(|i| BigInt::from(c.coefficients[i]) * tb.pow(i as u32) * wb.pow(3 - i as u32))
        .sum();
    let den = BigInt::from(128) * wb.pow(3);
    let (yp, rem) = num.div_mod_floor(&den);
    let y = if l == 1 {
        c.left_value
    } else if r == 1 {
        c.right_value
    } else {
        yp.to_i64().unwrap()
    };
    assert_eq!(y, input.y);
    assert_eq!(c.kind, 1);
    assert!(w > 0 && w < (1 << 17));
    let remainder = if interior == 1 { rem } else { BigInt::zero() };
    let mut v = vec![Fr::ZERO; columns::<B>()];
    for (i, x) in [
        c.kind,
        (j + 1) as i64,
        c.left,
        w,
        c.coefficients[0],
        c.coefficients[1],
        c.coefficients[2],
        c.coefficients[3],
        c.left_value,
        c.right_value,
        input.x,
        y,
        t,
        l,
        r,
        interior,
    ]
    .iter()
    .enumerate()
    {
        v[i] = field(*x);
    }
    // Main-table endpoints keep their fixed endpoint values. Interior points in a
    // range-enabled cell prove both child inequalities using bounded integer digits.
    let mode = !c.ranges.is_empty();
    let child = if mode && interior == 1 {
        Some(
            c.ranges
                .iter()
                .find(|r| r.lo <= input.x && input.x <= r.hi)
                .expect("missing child range"),
        )
    } else {
        None
    };
    let extra = columns::<B>() - 4;
    let (lower_gap, upper_gap) = if let Some(r) = child {
        assert_eq!(input.y, r.y);
        v[extra + 2] = field(r.lo);
        v[extra + 3] = field(r.hi);
        (BigInt::from(input.x - r.lo), BigInt::from(r.hi - input.x))
    } else {
        (remainder.clone(), den - 1 - remainder)
    };
    v[extra] = field(i64::from(mode));
    v[extra + 1] = field(i64::from(child.is_some()));
    let values = [
        BigInt::from(t - interior),
        BigInt::from(w - t - interior),
        BigInt::from(y + BIAS),
        lower_gap,
        upper_gap,
    ];
    for ((start, count), value) in groups::<B>().into_iter().zip(values) {
        limbs::<B>(&mut v, start, count, value);
    }
    v
}

impl<const B: usize> Circuit<Fr> for Joint<B> {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    fn without_witnesses(&self) -> Self {
        Self {
            table: self.table.clone(),
            rows: vec![None; self.rows.len()],
        }
    }
    fn configure(m: &mut ConstraintSystem<Fr>) -> Config {
        // Exactly one coefficient table and one range table, shared across all lanes.
        let child = std::array::from_fn(|_| m.lookup_table_column());
        let extra = columns::<B>() - 4;
        let tab: Vec<_> = (0..12).map(|_| m.lookup_table_column()).collect();
        let byte = m.lookup_table_column();
        let mut lanes = Vec::with_capacity(packing_lanes());
        for _lane in 0..packing_lanes() {
            let q = m.complex_selector();
            let a: Vec<_> = (0..columns::<B>()).map(|_| m.advice_column()).collect();
            let public: [Column<Instance>; 3] = std::array::from_fn(|_| m.instance_column());
            for i in [0, 10, 11] {
                m.enable_equality(a[i]);
            }
            for p in public {
                m.enable_equality(p);
            }
            m.lookup("function-tagged complete fixed row", |m| {
                let s = m.query_selector(q);
                let mut v = vec![(s.clone(), tab[0])];
                for i in 0..10 {
                    v.push((
                        s.clone() * m.query_advice(a[i], Rotation::cur()),
                        tab[i + 1],
                    ));
                }
                v.push((s * m.query_advice(a[extra], Rotation::cur()), tab[11]));
                v
            });
            m.lookup("parent id, child bounds and public output", |m| {
                let active = m.query_selector(q) * m.query_advice(a[extra + 1], Rotation::cur());
                [1, extra + 2, extra + 3, 11]
                    .into_iter()
                    .zip(child)
                    .map(|(i, col)| (active.clone() * m.query_advice(a[i], Rotation::cur()), col))
                    .collect()
            });
            for col in &a[16..extra] {
                m.lookup("integer radix digit membership", |m| {
                    vec![(
                        m.query_selector(q) * m.query_advice(*col, Rotation::cur()),
                        byte,
                    )]
                });
            }
            m.create_gate(
                "exact integer polynomial, endpoints and width-dependent ranges",
                |m| {
                    let s = m.query_selector(q);
                    let v: Vec<_> = a
                        .iter()
                        .map(|c| m.query_advice(*c, Rotation::cur()))
                        .collect();
                    let groups: Vec<_> = groups::<B>()
                        .iter()
                        .map(|(start, n)| {
                            (0..*n).fold(constant(0), |acc, i| {
                                acc + v[start + i].clone()
                                    * Expression::Constant((0..B * i).fold(Fr::ONE, |z, _| z + z))
                            })
                        })
                        .collect();
                    let w = v[3].clone();
                    let t = v[12].clone();
                    let y = v[11].clone();
                    let l = v[13].clone();
                    let r = v[14].clone();
                    let inside = v[15].clone();
                    let sub = v[extra + 1].clone();
                    let den = constant(128) * w.clone() * w.clone() * w.clone();
                    let polynomial = v[4].clone() * w.clone() * w.clone() * w.clone()
                        + v[5].clone() * t.clone() * w.clone() * w.clone()
                        + v[6].clone() * t.clone() * t.clone() * w.clone()
                        + v[7].clone() * t.clone() * t.clone() * t.clone();
                    vec![
                        v[10].clone() - v[2].clone() - t.clone(),
                        l.clone() * (l.clone() - constant(1)),
                        r.clone() * (r.clone() - constant(1)),
                        inside.clone() * (inside.clone() - constant(1)),
                        l.clone() + r.clone() + inside.clone() - constant(1),
                        l.clone() * t.clone(),
                        r.clone() * (t.clone() - w.clone()),
                        groups[0].clone() - t.clone() + inside.clone(),
                        groups[1].clone() - w + t + inside.clone(),
                        groups[2].clone() - y.clone() - constant(BIAS),
                        sub.clone() - inside.clone() * v[extra].clone(),
                        sub.clone() * (groups[3].clone() - v[10].clone() + v[extra + 2].clone()),
                        sub.clone() * (groups[4].clone() - v[extra + 3].clone() + v[10].clone()),
                        (constant(1) - sub.clone())
                            * (groups[3].clone() + groups[4].clone() - den.clone() + constant(1)),
                        (inside - sub) * (polynomial - y.clone() * den - groups[3].clone()),
                        l * (y.clone() - v[8].clone()),
                        r * (y.clone() - v[9].clone()),
                    ]
                    .into_iter()
                    .map(|x| s.clone() * x)
                    .collect::<Vec<_>>()
                },
            );
            lanes.push(LaneConfig { q, a, public });
        }
        Config {
            lanes,
            tab,
            byte,
            child,
        }
    }
    fn synthesize(&self, c: Config, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
        layouter.assign_table(
            || "fixed functions",
            |mut t| {
                for col in &c.tab {
                    t.assign_cell(|| "disabled", *col, 0, || Value::known(Fr::ZERO))?;
                }
                for (i, r) in self.table.iter().enumerate() {
                    let values = [
                        1,
                        r.kind,
                        (i + 1) as i64,
                        r.left,
                        r.width,
                        r.coefficients[0],
                        r.coefficients[1],
                        r.coefficients[2],
                        r.coefficients[3],
                        r.left_value,
                        r.right_value,
                        i64::from(!r.ranges.is_empty()),
                    ];
                    for (col, v) in c.tab.iter().zip(values) {
                        t.assign_cell(|| "tuple", *col, i + 1, || Value::known(field(v)))?;
                    }
                }
                Ok(())
            },
        )?;
        layouter.assign_table(
            || "fixed output ranges keyed by main cell",
            |mut table| {
                for col in c.child {
                    table.assign_cell(|| "inactive", col, 0, || Value::known(Fr::ZERO))?;
                }
                let mut offset = 1;
                for (i, cell) in self.table.iter().enumerate() {
                    for r in &cell.ranges {
                        for (col, value) in
                            c.child.into_iter().zip([(i + 1) as i64, r.lo, r.hi, r.y])
                        {
                            table.assign_cell(
                                || "range",
                                col,
                                offset,
                                || Value::known(field(value)),
                            )?;
                        }
                        offset += 1;
                    }
                }
                Ok(())
            },
        )?;
        layouter.assign_table(
            || "bounded radix range table",
            |mut t| {
                for i in 0..(1usize << B) {
                    t.assign_cell(|| "byte", c.byte, i, || Value::known(Fr::from(i as u64)))?;
                }
                Ok(())
            },
        )?;
        let public_cells = layouter.assign_region(
            || "both functions",
            |mut reg| {
                let mut public_cells = Vec::new();
                for (i, row) in self.rows.iter().enumerate() {
                    let lane = &c.lanes[i % c.lanes.len()];
                    let physical_row = i / c.lanes.len();
                    // Per-lane selector leaves absent cells in a partial final row disabled.
                    lane.q.enable(&mut reg, physical_row)?;
                    let mut chosen = Vec::new();
                    for j in 0..columns::<B>() {
                        let v = row
                            .as_ref()
                            .map(|r| Value::known(r[j]))
                            .unwrap_or(Value::unknown());
                        let cell =
                            reg.assign_advice(|| "witness", lane.a[j], physical_row, || v)?;
                        if [0, 10, 11].contains(&j) {
                            chosen.push(cell.cell());
                        }
                    }
                    public_cells.push(chosen);
                }
                Ok(public_cells)
            },
        )?;
        for (i, row) in public_cells.iter().enumerate() {
            for j in 0..3 {
                layouter.constrain_instance(
                    row[j],
                    c.lanes[i % c.lanes.len()].public[j],
                    i / c.lanes.len(),
                )?;
            }
        }
        Ok(())
    }
}

fn instance(inputs: &[Input]) -> Vec<Vec<Fr>> {
    let lanes = packing_lanes();
    let mut public = vec![Vec::new(); 3 * lanes];
    for (i, input) in inputs.iter().enumerate() {
        let lane = i % lanes;
        for (j, value) in [input.kind, input.x, input.y].into_iter().enumerate() {
            public[3 * lane + j].push(field(value));
        }
    }
    public
}
fn k_for<const B: usize>(c: &Joint<B>) -> u32 {
    (c.table
        .len()
        .max(c.table.iter().map(|v| v.ranges.len()).sum::<usize>())
        .max(packed_rows(c.rows.len()))
        .max(1usize << B)
        + 64)
        .next_power_of_two()
        .trailing_zeros()
}
fn verify(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    bytes: &[u8],
    public: &[Vec<Fr>],
) -> Result<(), Error> {
    let instances: Vec<&[Fr]> = public.iter().map(|r| r.as_slice()).collect();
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
        &[instances.as_slice()],
        &mut reader,
    )
}

fn correctness_main<const B: usize>() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let action = &args[1];
    let source = Path::new(&args[2]);
    let out = Path::new(&args[3]);
    if action == "verify" {
        let public: Vec<Input> = serde_json::from_slice(&fs::read(source)?)?;
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(out.join("params.bin"))?,
            SerdeFormat::Processed,
        )?;
        let vk = VerifyingKey::<G1Affine>::read::<_, Joint<B>>(
            &mut fs::File::open(out.join("vk.bin"))?,
            SerdeFormat::Processed,
        )?;
        verify(
            &params,
            &vk,
            &fs::read(out.join("joint.proof"))?,
            &instance(&public),
        )?;
        fs::write(
            out.join("independent_verification.json"),
            serde_json::to_vec_pretty(
                &json!({"passed":true,"loaded_witness":false,"public_operations":public.len()}),
            )?,
        )?;
        println!("independent verification passed");
        return Ok(());
    }
    let case: Case = serde_json::from_slice(&fs::read(source)?)?;
    assert_table_cap::<B>(&case.cells);
    assert!(!case.cells.is_empty());
    assert!(!case.inputs.is_empty());
    for cell in &case.cells {
        assert!(cell.kind == 1 && cell.width > 0 && cell.width < (1 << 17));
        assert!(
            cell.coefficients.len() == 4
                && cell
                    .coefficients
                    .iter()
                    .all(|v| v.unsigned_abs() < (1 << 40))
        );
        assert!(
            cell.left_value.unsigned_abs() < (1 << 47)
                && cell.right_value.unsigned_abs() < (1 << 47)
        );
    }
    let rows: Vec<_> = case
        .inputs
        .iter()
        .map(|r| Some(row::<B>(&case.cells, r)))
        .collect();
    let circuit = Joint::<B> {
        table: case.cells.clone(),
        rows,
    };
    let public = instance(&case.inputs);
    let k = k_for(&circuit);
    MockProver::run(k, &circuit, public.clone())?.assert_satisfied();
    let boundaries = Joint::<B> {
        table: case.cells.clone(),
        rows: case
            .boundary_inputs
            .iter()
            .map(|r| Some(row::<B>(&case.cells, r)))
            .collect(),
    };
    MockProver::run(
        k_for(&boundaries),
        &boundaries,
        instance(&case.boundary_inputs),
    )?
    .assert_satisfied();
    // Mutate actual witness columns, not merely the host-side validator.
    let mut rejected = Vec::new();
    for (name, col) in [
        ("function", 0),
        ("table_index", 1),
        ("left", 2),
        ("width", 3),
        ("coefficient", 4),
        ("input", 10),
        ("output", 11),
        ("offset", 12),
        ("endpoint_flag", 13),
        ("interior_flag", 15),
        ("low_limb", 16),
        ("width_complement", groups::<B>()[1].0),
        ("remainder", groups::<B>()[3].0),
        ("remainder_complement", groups::<B>()[4].0),
    ] {
        let mut bad = circuit.clone();
        bad.rows[0].as_mut().unwrap()[col] += Fr::ONE;
        assert!(
            MockProver::run(k, &bad, public.clone())?.verify().is_err(),
            "accepted {name}"
        );
        rejected.push(name);
    }
    let mut fractional = circuit.clone();
    fractional.rows[0].as_mut().unwrap()[16] = Fr::from(2).invert().unwrap();
    assert!(MockProver::run(k, &fractional, public.clone())?
        .verify()
        .is_err());
    rejected.push("fractional_range_limb");
    // Preserve the reconstructed integer but use an illegal digit.
    // This must fail membership, independently of the arithmetic gates.
    let mut carried = circuit.clone();
    carried.rows[0].as_mut().unwrap()[16] += Fr::from(1u64 << B);
    carried.rows[0].as_mut().unwrap()[17] -= Fr::ONE;
    assert!(MockProver::run(k, &carried, public.clone())?
        .verify()
        .is_err());
    rejected.push("out_of_range_digit_same_integer");
    // Check every active lane at its last real input, including nonzero lanes.
    let mut lane_checks = Vec::new();
    for lane in 0..packing_lanes().min(case.inputs.len()) {
        let last = lane + ((case.inputs.len() - 1 - lane) / packing_lanes()) * packing_lanes();
        for (label, col) in [("output", 11), ("coefficient", 4)] {
            let mut bad = circuit.clone();
            bad.rows[last].as_mut().unwrap()[col] += Fr::ONE;
            assert!(
                MockProver::run(k, &bad, public.clone())?.verify().is_err(),
                "accepted lane {lane} {label}"
            );
        }
        for component in 0..3 {
            let mut bad = public.clone();
            bad[3 * lane + component][last / packing_lanes()] += Fr::ONE;
            assert!(
                MockProver::run(k, &circuit, bad)?.verify().is_err(),
                "unbound public lane {lane} component {component}"
            );
        }
        lane_checks.push(json!({"lane":lane,"last_input_index":last,"wrong_witness_output_coefficient_rejected":true,"wrong_public_kind_input_output_rejected":true}));
    }
    // Always exercise a non-divisible final physical row when lanes>1.
    let ragged_count = 2 * packing_lanes() + 1;
    let ragged_inputs: Vec<_> = (0..ragged_count)
        .map(|i| case.inputs[i % case.inputs.len()].clone())
        .collect();
    let ragged = Joint::<B> {
        table: case.cells.clone(),
        rows: ragged_inputs
            .iter()
            .map(|v| Some(row::<B>(&case.cells, v)))
            .collect(),
    };
    let ragged_public = instance(&ragged_inputs);
    let ragged_k = k_for(&ragged);
    MockProver::run(ragged_k, &ragged, ragged_public.clone())?.assert_satisfied();
    for lane in 0..packing_lanes() {
        let last = lane + ((ragged_count - 1 - lane) / packing_lanes()) * packing_lanes();
        let mut bad = ragged_public.clone();
        bad[3 * lane + 2][last / packing_lanes()] += Fr::ONE;
        assert!(
            MockProver::run(ragged_k, &ragged, bad)?.verify().is_err(),
            "unbound ragged lane {lane}"
        );
    }
    fs::create_dir(out)?;
    let params = ParamsKZG::<Bn256>::setup(k, OsRng);
    params.write_custom(
        &mut fs::File::create(out.join("params.bin"))?,
        SerdeFormat::Processed,
    )?;
    let vk = keygen_vk(&params, &circuit.without_witnesses())?;
    let pk = keygen_pk(&params, vk, &circuit.without_witnesses())?;
    pk.get_vk().write(
        &mut fs::File::create(out.join("vk.bin"))?,
        SerdeFormat::Processed,
    )?;
    let inst: Vec<&[Fr]> = public.iter().map(|r| r.as_slice()).collect();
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
        &[circuit.clone()],
        &[inst.as_slice()],
        OsRng,
        &mut transcript,
    )?;
    let proof = transcript.finalize();
    let seconds = start.elapsed().as_secs_f64();
    verify(&params, pk.get_vk(), &proof, &public)?;
    let mut corrupted = proof.clone();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 1;
    assert!(verify(&params, pk.get_vk(), &corrupted, &public).is_err());
    let mut wrong = public.clone();
    wrong[2][0] += Fr::ONE;
    assert!(verify(&params, pk.get_vk(), &proof, &wrong).is_err());
    for lane in 0..packing_lanes().min(case.inputs.len()) {
        let last = lane + ((case.inputs.len() - 1 - lane) / packing_lanes()) * packing_lanes();
        for component in [1, 2] {
            let mut bad = public.clone();
            bad[3 * lane + component][last / packing_lanes()] += Fr::ONE;
            assert!(
                verify(&params, pk.get_vk(), &proof, &bad).is_err(),
                "accepted proof with wrong lane {lane} public component {component}"
            );
        }
    }
    let mut changed = circuit.without_witnesses();
    changed.table[0].coefficients[0] += 1;
    let wrong_vk = keygen_vk(&params, &changed)?;
    assert!(verify(&params, &wrong_vk, &proof, &public).is_err());
    fs::write(out.join("joint.proof"), &proof)?;
    fs::write(
        out.join("public.json"),
        serde_json::to_vec_pretty(&case.inputs)?,
    )?;
    fs::write(
        out.join("verification.json"),
        serde_json::to_vec_pretty(
            &json!({"id":case.id,"passed":true,"k":k,"coefficient_rows":case.cells.len(),"physical_range_rows":1usize<<B,"digit_bits":B,"operations":case.inputs.len(),"packing_lanes":packing_lanes(),"actual_input_rows":packed_rows(case.inputs.len()),"per_lane_advice_columns":columns::<B>(),"lane_checks":lane_checks,"ragged_count":ragged_count,"ragged_lane_binding_passed":true,"every_active_lane_wrong_public_proof_rejected":true,"actual_proof_active_lanes":packing_lanes().min(case.inputs.len()),"boundary_operations_checked":case.boundary_inputs.len(),"witness_tampering_rejected":rejected,"wrong_public_rejected":true,"corrupt_proof_rejected":true,"changed_table_key_rejected":true,"proof_bytes":proof.len(),"single_proof_seconds_not_benchmark":seconds,"no_wrap_bound":"<2^112 < BN254 scalar modulus; coefficients<2^40, widths<2^17, offsets constrained via bounded complements, outputs biased 48-bit, remainder rounded-up 60-bit","scope":"public integer GELU evaluations only; excludes attention max/mask/subtraction, softmax division and model"}),
        )?,
    )?;
    println!(
        "{} joint proof passed, {} operations",
        case.id,
        case.inputs.len()
    );
    Ok(())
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

fn process_peak_rss() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        #[cfg(target_os = "macos")]
        {
            usage.ru_maxrss as u64
        }
        #[cfg(not(target_os = "macos"))]
        {
            usage.ru_maxrss as u64 * 1024
        }
    }
}
// Usage:
// prepare SOURCE_PARAMS PARAM_DIR K [K ...] (separate, unmeasured process)
// bench CASE_JSON NEW_OUT PARAM_DIR BATCH_SIZE
// verify_stream OUT (only public values, params and verifying key; no witness)
// prove CASE_JSON NEW_OUT / verify PUBLIC_JSON OUT retain the original checks.
fn padded_chunk(inputs: &[Input], start: usize, batch: usize) -> Vec<Input> {
    let mut values = inputs[start..inputs.len().min(start + batch)].to_vec();
    assert!(!values.is_empty());
    let padding = values.last().unwrap().clone();
    values.resize(batch, padding);
    values
}
fn save_json(
    path: impl AsRef<Path>,
    value: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}
fn validate_case<const B: usize>(case: &Case) {
    if std::env::var("ALLOW_LARGE_RANGE_TABLE").as_deref() != Ok("1") {
        assert_table_cap::<B>(&case.cells);
    }
    assert!(!case.cells.is_empty() && !case.inputs.is_empty());
    for c in &case.cells {
        assert!(c.kind == 1 && c.width > 0 && c.width < (1 << 17));
        assert!(
            c.coefficients.len() == 4
                && c.coefficients.iter().all(|v| v.unsigned_abs() < (1 << 40))
        );
        assert!(
            c.left_value.unsigned_abs() < (1 << 47) && c.right_value.unsigned_abs() < (1 << 47)
        );
    }
}
fn run<const B: usize>() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 2 {
        return Err("expected prepare, bench, verify_stream, prove, or verify".into());
    }
    if args[1] == "prepare" {
        assert!(args.len() >= 5);
        let source = Path::new(&args[2]);
        let target = Path::new(&args[3]);
        fs::create_dir_all(target)?;
        let params =
            ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(source)?, SerdeFormat::Processed)?;
        for raw in &args[4..] {
            let k: u32 = raw.parse()?;
            assert!(k <= params.k());
            let path = target.join(format!("k{k}.bin"));
            assert!(!path.exists(), "refusing to overwrite params");
            let mut small = params.clone();
            small.downsize(k);
            small.write_custom(&mut fs::File::create(path)?, SerdeFormat::Processed)?;
        }
        println!(
            "derived requested parameters from k{} in separate process",
            params.k()
        );
        return Ok(());
    }
    if args[1] == "verify_stream" {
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
        let before = rss();
        let start = Instant::now();
        let out = Path::new(&args[2]);
        let metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("timing.json"))?)?;
        let all: Vec<Input> = serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
        assert_eq!(
            metadata["packing_lanes"].as_u64().unwrap() as usize,
            packing_lanes(),
            "PACKING_LANES differs from proving run"
        );
        assert_eq!(
            metadata["digit_bits"].as_u64().unwrap() as usize,
            B,
            "RANGE_DIGIT_BITS differs from proving run"
        );
        let batch = metadata["batch_size"].as_u64().unwrap() as usize;
        assert_eq!(all.len(), metadata["inputs"].as_u64().unwrap() as usize);
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(metadata["params_path"].as_str().unwrap())?,
            SerdeFormat::Processed,
        )?;
        let vk = VerifyingKey::<G1Affine>::read::<_, Joint<B>>(
            &mut fs::File::open(out.join("vk.bin"))?,
            SerdeFormat::Processed,
        )?;
        let mut checks = Vec::new();
        let mut verify_seconds = 0.;
        let mut negative_seconds = 0.;
        let warmup = padded_chunk(&all, 0, batch);
        verify(
            &params,
            &vk,
            &fs::read(out.join("warmup.proof"))?,
            &instance(&warmup),
        )?;
        let mut total_bytes = 0usize;
        for (index, offset) in (0..all.len()).step_by(batch).enumerate() {
            let public = instance(&padded_chunk(&all, offset, batch));
            let proof = fs::read(out.join(format!("batch_{index:05}.proof")))?;
            let begin = Instant::now();
            verify(&params, &vk, &proof, &public)?;
            let seconds = begin.elapsed().as_secs_f64();
            verify_seconds += seconds;
            let mut wrong = public.clone();
            wrong[2][0] += Fr::ONE;
            let begin = Instant::now();
            assert!(verify(&params, &vk, &proof, &wrong).is_err());
            let last = batch - 1;
            let last_lane = last % packing_lanes();
            let last_row = last / packing_lanes();
            for component in [1, 2] {
                let mut bad = public.clone();
                bad[3 * last_lane + component][last_row] += Fr::ONE;
                assert!(
                    verify(&params, &vk, &proof, &bad).is_err(),
                    "accepted last packed input/output"
                );
            }
            let rejected_seconds = begin.elapsed().as_secs_f64();
            negative_seconds += rejected_seconds;
            total_bytes += proof.len();
            checks.push(json!({"batch":index,"verified":true,"wrong_output_rejected":true,"last_packed_input_output_rejected":true,"last_checked_lane":last_lane,"verify_seconds":seconds,"negative_check_seconds":rejected_seconds,"proof_bytes":proof.len()}));
        }
        assert_eq!(
            checks.len(),
            metadata["formal_proofs"].as_u64().unwrap() as usize
        );
        assert_eq!(
            total_bytes,
            metadata["total_proof_bytes"].as_u64().unwrap() as usize
        );
        let end = Instant::now();
        let after = rss();
        flag.store(true, Ordering::Release);
        let sampled = sampler.join().unwrap();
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
        let gap = trace.windows(2).map(|w| w[1].0 - w[0].0).fold(0., f64::max);
        fs::write(
            out.join("verification_rss.json"),
            serde_json::to_vec(&trace)?,
        )?;
        save_json(
            out.join("independent_verification.json"),
            &json!({"passed":true,"loaded_witness":false,"warmup_verified":true,"formal_proofs_checked":checks.len(),"valid_verify_seconds":verify_seconds,"negative_check_seconds":negative_seconds,"entire_verifier_seconds":seconds,"process_lifetime_peak_rss_bytes":process_peak_rss(),"peak_rss_bytes":peak,"max_sampling_gap_seconds":gap,"memory_scope":"Independent verifier process including params/vk/public load, warmup verification, valid verification and negative checks; target 1ms sampled RSS, not instantaneous peak", "total_proof_bytes":total_bytes,"checks":checks}),
        )?;
        println!(
            "independent verification: {} formal proofs plus warmup, all wrong outputs rejected",
            checks.len()
        );
        return Ok(());
    }
    if args[1] != "bench" {
        return correctness_main::<B>();
    }
    assert_eq!(args.len(), 6, "bench CASE NEW_OUT PARAM_DIR BATCH_SIZE");
    let process_start = Instant::now();
    let source = Path::new(&args[2]);
    let out = Path::new(&args[3]);
    let parameter_root = Path::new(&args[4]);
    let batch: usize = args[5].parse()?;
    assert!(batch > 0);
    let case: Case = serde_json::from_slice(&fs::read(source)?)?;
    validate_case::<B>(&case);
    fs::create_dir(out)?;
    let shape = Joint::<B> {
        table: case.cells.clone(),
        rows: vec![None; batch],
    };
    let k = k_for(&shape);
    let param_path = fs::canonicalize(parameter_root.join(format!("k{k}.bin")))?;
    let load_start = Instant::now();
    let params =
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&param_path)?, SerdeFormat::Processed)?;
    assert_eq!(params.k(), k);
    let params_load_seconds = load_start.elapsed().as_secs_f64();
    let key_start = Instant::now();
    let vk = keygen_vk(&params, &shape)?;
    let pk = keygen_pk(&params, vk, &shape)?;
    let keygen_seconds = key_start.elapsed().as_secs_f64();
    pk.get_vk().write(
        &mut fs::File::create(out.join("vk.bin"))?,
        SerdeFormat::Processed,
    )?;
    fs::write(out.join("public.json"), serde_json::to_vec(&case.inputs)?)?;
    let mut cs = ConstraintSystem::<Fr>::default();
    Joint::<B>::configure(&mut cs);
    // Exactly one batch warmup. Drop its witness before measuring the full stream.
    let warmup_start = Instant::now();
    {
        let values = padded_chunk(&case.inputs, 0, batch);
        let public = instance(&values);
        let circuit = Joint::<B> {
            table: case.cells.clone(),
            rows: values
                .iter()
                .map(|v| Some(row::<B>(&case.cells, v)))
                .collect(),
        };
        let inst: Vec<&[Fr]> = public.iter().map(|v| v.as_slice()).collect();
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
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
            &[circuit],
            &[inst.as_slice()],
            OsRng,
            &mut transcript,
        )?;
        fs::write(out.join("warmup.proof"), transcript.finalize())?;
    }
    let warmup_seconds = warmup_start.elapsed().as_secs_f64();
    // One RSS trace spans all batches, witness creation, between-batch gaps and writes.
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
    let before = rss();
    let formal_start = Instant::now();
    let mut measurements = Vec::new();
    let mut total_prove_seconds = 0.;
    let mut total_compute_seconds = 0.;
    let mut total_write_seconds = 0.;
    let mut total_bytes = 0usize;
    for (index, offset) in (0..case.inputs.len()).step_by(batch).enumerate() {
        let compute_start = Instant::now();
        let values = padded_chunk(&case.inputs, offset, batch);
        let public = instance(&values);
        let circuit = Joint::<B> {
            table: case.cells.clone(),
            rows: values
                .iter()
                .map(|v| Some(row::<B>(&case.cells, v)))
                .collect(),
        };
        let inst: Vec<&[Fr]> = public.iter().map(|v| v.as_slice()).collect();
        let circuits = [circuit];
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
        let prove_start = Instant::now();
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
            &circuits,
            &[inst.as_slice()],
            OsRng,
            &mut transcript,
        )?;
        let proof = transcript.finalize();
        let proof_seconds = prove_start.elapsed().as_secs_f64();
        let compute_seconds = compute_start.elapsed().as_secs_f64();
        total_prove_seconds += proof_seconds;
        total_compute_seconds += compute_seconds;
        total_bytes += proof.len();
        let write_start = Instant::now();
        fs::write(out.join(format!("batch_{index:05}.proof")), &proof)?;
        let write_seconds = write_start.elapsed().as_secs_f64();
        total_write_seconds += write_seconds;
        measurements.push(json!({"batch":index,"input_offset":offset,"real_inputs":(case.inputs.len()-offset).min(batch),"padded_inputs":batch-(case.inputs.len()-offset).min(batch),"proof_seconds":proof_seconds,"witness_and_proof_seconds":compute_seconds,"write_seconds":write_seconds,"proof_bytes":proof.len()}));
    }
    let formal_end = Instant::now();
    let after = rss();
    flag.store(true, Ordering::Release);
    let sampled = sampler.join().unwrap();
    let formal_wall_seconds = (formal_end - formal_start).as_secs_f64();
    let mut trace = vec![(0., before)];
    trace.extend(
        sampled
            .into_iter()
            .filter(|(t, _)| *t >= formal_start && *t <= formal_end)
            .map(|(t, v)| ((t - formal_start).as_secs_f64(), v)),
    );
    trace.push((formal_wall_seconds, after));
    let peak = trace.iter().map(|r| r.1).max().unwrap();
    let max_gap = trace.windows(2).map(|w| w[1].0 - w[0].0).fold(0., f64::max);
    fs::write(out.join("formal_rss.json"), serde_json::to_vec(&trace)?)?;
    let process_seconds = process_start.elapsed().as_secs_f64();
    let formal_proofs = measurements.len();
    save_json(
        out.join("timing.json"),
        &json!({
            "id":case.id,"batch_size":batch,"inputs":case.inputs.len(),"packing_lanes":packing_lanes(),"actual_input_rows":packed_rows(batch),"per_lane_advice_columns":columns::<B>(),"per_lane_lookup_arguments":2+columns::<B>()-20,"coefficient_table_copies":1,"range_table_copies":1,"fixed_table_columns":17,"child_range_rows":case.cells.iter().map(|c|c.ranges.len()).sum::<usize>(),"selector_count":packing_lanes(),"per_lane_instance_columns":3,"formal_proofs":formal_proofs,"padded_inputs":formal_proofs*batch-case.inputs.len(),"padding_rule":"repeat final real input of last chunk; all padded kind/x/y are public and constrained", "k":k,"domain_rows":1usize<<k,"function_rows":case.cells.len(),"range_lookup_rows":1usize<<B,"digit_bits":B,"range_cap_relaxed":std::env::var("ALLOW_LARGE_RANGE_TABLE").as_deref()==Ok("1"),
            "fixed_columns":cs.num_fixed_columns(),"instance_columns":cs.num_instance_columns(),"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"constraint_degree":cs.degree(),
            "params_path":param_path,"params_load_seconds":params_load_seconds,"keygen_seconds":keygen_seconds,"warmup_seconds":warmup_seconds,"total_prove_seconds":total_prove_seconds,"total_witness_and_proof_seconds":total_compute_seconds,"total_proof_write_seconds":total_write_seconds,"formal_wall_seconds":formal_wall_seconds,"cold_estimate_excluding_warmup_seconds":params_load_seconds+keygen_seconds+formal_wall_seconds,"process_through_rss_write_seconds":process_seconds,"process_lifetime_peak_rss_bytes":process_peak_rss(),"peak_rss_bytes":peak,"before_rss_bytes":before,"max_sampling_gap_seconds":max_gap,"rss_samples":trace.len(),"total_proof_bytes":total_bytes,"batches":measurements,
            "timing_scope":"All real inputs exactly once in order plus declared constrained padding. One params/key generation reused for all batches. Total prove includes create_proof through finalize. Witness-and-proof adds padded values, public values and witnesses. Formal wall includes all batches, allocations/drops, bookkeeping and proof writes, excludes setup/keygen/warmup/verification. Independent verifier reports valid verification separately from negative tests.","cold_estimate_scope":"Only params load + keygen + formal wall; excludes initial JSON load, validation, key/public writes and warmup. Not a complete cold-process wall time.","lifetime_peak_scope":"OS getrusage high-water RSS for this process through metadata creation, includes input load, params, keygen, warmup, formal and trace write; distinct from formal sampled peak.","memory_scope":"Highest sampled whole-process RSS across full formal stream incl batch gaps, witnesses, writes and allocator retention; target 1ms, not guaranteed instantaneous peak. Params preparation/downsize is separate process. Full original input vector and coefficients remain resident."
        }),
    )?;
    println!(
        "{} batch={} inputs={} proofs={} k={} total={:.6}s wall={:.6}s peak={:.3}MiB",
        case.id,
        batch,
        case.inputs.len(),
        formal_proofs,
        k,
        total_prove_seconds,
        formal_wall_seconds,
        peak as f64 / 1048576.
    );
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bits: usize = std::env::var("RANGE_DIGIT_BITS")
        .unwrap_or_else(|_| "4".to_owned())
        .parse()?;
    match bits {
        4 => run::<4>(),
        8 => run::<8>(),
        _ => Err("RANGE_DIGIT_BITS must be 4 or 8".into()),
    }
}

#[cfg(test)]
mod child_range_tests {
    use super::*;

    #[test]
    fn child_output_bounds_and_routing_are_constrained() {
        // This fixed cubic equals (x+32)/4 before rounding.
        let cell = Cell {
            left: -32,
            width: 32,
            coefficients: vec![0, 1024, 0, 0],
            kind: 1,
            left_value: 0,
            right_value: 8,
            ranges: (0..8)
                .map(|y| OutputRange {
                    lo: -32 + 4 * y,
                    hi: -29 + 4 * y,
                    y,
                })
                .collect(),
        };
        let input = Input {
            kind: 1,
            x: -26,
            y: 1,
        };
        let table = vec![cell];
        let valid = row::<4>(&table, &input);
        let public = instance(&[input]);
        let check = |values, claims| {
            let circuit = Joint::<4> {
                table: table.clone(),
                rows: vec![Some(values)],
            };
            MockProver::run(7, &circuit, claims).unwrap().verify()
        };
        assert!(check(valid.clone(), public.clone()).is_ok());
        let extra = columns::<4>() - 4;
        for index in [1, extra, extra + 1, extra + 2, extra + 3] {
            let mut wrong = valid.clone();
            wrong[index] += Fr::ONE;
            assert!(check(wrong, public.clone()).is_err());
        }
        for forged_y in [0, 2] {
            let mut wrong = valid.clone();
            wrong[11] = field(forged_y);
            limbs::<4>(
                &mut wrong,
                groups::<4>()[2].0,
                groups::<4>()[2].1,
                BigInt::from(BIAS + forged_y),
            );
            let claims = instance(&[Input {
                kind: 1,
                x: -26,
                y: forged_y,
            }]);
            assert!(check(wrong.clone(), claims.clone()).is_err());
            // Pick a real sibling whose output matches the forgery. Membership
            // now succeeds, but the public input is outside the sibling bounds.
            wrong[extra + 2] = field(-32 + 4 * forged_y);
            wrong[extra + 3] = field(-29 + 4 * forged_y);
            assert!(check(wrong, claims).is_err());
        }
    }
}
