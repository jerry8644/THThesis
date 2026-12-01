//! All original GELU claims are bound by an in-circuit multiset check over (position, x, y).
use ff::{BatchInvert, Field};
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{
        create_proof, keygen_pk, keygen_vk, verify_proof, Advice, Challenge, Circuit, Column,
        ConstraintSystem, Error, Expression, FirstPhase, Fixed, Instance, SecondPhase, Selector,
        TableColumn, VerifyingKey,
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
use std::{fs, path::Path, time::Instant};

const LANES: usize = 41;
const PUBLIC_LANES: usize = 8;
// Reuse the original 4-bit digit columns on conversion rows. Each lane
// bounds two signed differences using three 4-bit digits per difference.
const X_BASE: usize = 16 + 6 * LANES;
const USED_BASE: usize = X_BASE + LANES;
const WORK_COLUMNS: usize = USED_BASE + LANES;
const BIAS: i64 = 1 << 47;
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
    16 + groups::<B>().iter().map(|(_, n)| n).sum::<usize>()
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
struct Cell {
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
    let values = [
        BigInt::from(t - interior),
        BigInt::from(w - t - interior),
        BigInt::from(y + BIAS),
        remainder.clone(),
        den - 1 - remainder,
    ];
    for ((start, count), value) in groups::<B>().into_iter().zip(values) {
        limbs::<B>(&mut v, start, count, value);
    }
    v
}

#[derive(Clone, Copy)]
struct Band {
    lo: i64,
    hi: i64,
    y: i64,
}
#[derive(Clone, Copy, Default)]
struct Slot {
    pos: usize,
    x: i64,
}
#[derive(Clone)]
struct Group {
    band: usize,
    slots: [Slot; LANES],
}
#[derive(Clone)]
struct Mixed {
    case: Case,
    bands: Vec<Band>,
    direct: Vec<usize>,
    groups: Vec<Group>,
}
impl Mixed {
    fn new(case: Case) -> Self {
        let mut bands: Vec<Band> = vec![];
        for c in &case.cells {
            if !(-8192..0).contains(&c.left) {
                continue;
            }
            let w = i128::from(c.width);
            for x in c.left + 1..=(c.left + c.width).min(-1) {
                let t = i128::from(x - c.left);
                let y = if t == w {
                    c.right_value
                } else {
                    let n: i128 = c
                        .coefficients
                        .iter()
                        .enumerate()
                        .map(|(i, a)| i128::from(*a) * t.pow(i as u32) * w.pow(3 - i as u32))
                        .sum();
                    n.div_euclid(128 * w * w * w) as i64
                };
                if x > c.left + 1 && bands.last().unwrap().y == y {
                    bands.last_mut().unwrap().hi = x
                } else {
                    bands.push(Band { lo: x, hi: x, y });
                }
            }
        }
        assert_eq!(bands.len(), 718);
        let mut direct = vec![];
        let mut buckets = vec![Vec::new(); bands.len()];
        for (i, v) in case.inputs.iter().enumerate() {
            assert_eq!(v.kind, 1);
            if (-8191..0).contains(&v.x) {
                let j = bands.partition_point(|b| b.hi < v.x);
                assert_eq!(v.y, bands[j].y);
                buckets[j].push(Slot { pos: i + 1, x: v.x });
            } else {
                direct.push(i);
            }
        }
        let mut groups = vec![];
        for (band, bucket) in buckets.iter().enumerate() {
            for chunk in bucket.chunks(LANES) {
                let mut slots = [Slot {
                    pos: 0,
                    x: bands[band].lo,
                }; LANES];
                slots[..chunk.len()].copy_from_slice(chunk);
                groups.push(Group { band, slots });
            }
        }
        Self {
            case,
            bands,
            direct,
            groups,
        }
    }
    fn formulas(&self) -> usize {
        self.bands.len() + self.direct.len()
    }
    fn height(&self) -> usize {
        self.formulas() + self.groups.len()
    }
    fn routed(&self, i: usize, j: usize) -> (usize, i64, i64) {
        if i < self.bands.len() {
            return (0, 0, 0);
        }
        if i < self.formulas() {
            if j != 0 {
                return (0, 0, 0);
            }
            let p = self.direct[i - self.bands.len()];
            let v = &self.case.inputs[p];
            return (p + 1, v.x, v.y);
        }
        let g = &self.groups[i - self.formulas()];
        let slot = g.slots[j];
        if slot.pos == 0 {
            (0, 0, 0)
        } else {
            (slot.pos, slot.x, self.bands[g.band].y)
        }
    }
}
#[derive(Clone, Debug)]
struct Config {
    a: Vec<Column<Advice>>,
    pos: [Column<Advice>; LANES],
    z: [Column<Advice>; LANES],
    theta: Challenge,
    gamma: Challenge,
    q: Selector,
    group: Selector,
    rep: Selector,
    direct: Selector,
    active: Selector,
    pubrow: Selector,
    edge: Selector,
    first_pos: Column<Fixed>,
    lo: Column<Fixed>,
    hi: Column<Fixed>,
    tab: Vec<TableColumn>,
    byte: TableColumn,
}
impl Circuit<Fr> for Mixed {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;
    // The fixed layout depends on capacity and fixed coefficient data only.
    // Original positions, group membership and slot occupancy are advice values.
    fn without_witnesses(&self) -> Self {
        self.clone()
    }
    fn configure(m: &mut ConstraintSystem<Fr>) -> Config {
        let q = m.complex_selector();
        let group = m.complex_selector();
        let rep = m.complex_selector();
        let direct = m.complex_selector();
        let active = m.complex_selector();
        let pubrow = m.complex_selector();
        let edge = m.complex_selector();
        let a: Vec<_> = (0..WORK_COLUMNS).map(|_| m.advice_column()).collect();
        let pos = std::array::from_fn(|_| m.advice_column());
        let public: [[Column<Instance>; 3]; PUBLIC_LANES] =
            std::array::from_fn(|_| std::array::from_fn(|_| m.instance_column()));
        let tab: Vec<_> = (0..11).map(|_| m.lookup_table_column()).collect();
        let byte = m.lookup_table_column();
        let first_pos = m.fixed_column();
        let lo = m.fixed_column();
        let hi = m.fixed_column();
        let theta = m.challenge_usable_after(FirstPhase);
        let gamma = m.challenge_usable_after(FirstPhase);
        let z: [Column<Advice>; LANES] = std::array::from_fn(|_| m.advice_column_in(SecondPhase));
        m.lookup("function-tagged complete fixed row", |m| {
            let s = m.query_selector(q);
            let mut v = vec![(s.clone(), tab[0])];
            for i in 0..10 {
                v.push((
                    s.clone() * m.query_advice(a[i], Rotation::cur()),
                    tab[i + 1],
                ));
            }
            v
        });
        for (i, col) in a[16..X_BASE].iter().enumerate() {
            m.lookup("bounded digit", |m| {
                let mut s = m.query_selector(group);
                if i < columns::<4>() - 16 {
                    s = s + m.query_selector(q);
                }
                vec![(s * m.query_advice(*col, Rotation::cur()), byte)]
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
                let groups: Vec<_> = groups::<4>()
                    .iter()
                    .map(|(start, n)| {
                        (0..*n).fold(constant(0), |acc, i| {
                            acc + v[start + i].clone()
                                * Expression::Constant((0..4 * i).fold(Fr::ONE, |z, _| z + z))
                        })
                    })
                    .collect();
                let w = v[3].clone();
                let t = v[12].clone();
                let y = v[11].clone();
                let l = v[13].clone();
                let r = v[14].clone();
                let inside = v[15].clone();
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
                    groups[3].clone() + groups[4].clone() - den.clone() + constant(1),
                    inside * (polynomial - y.clone() * den - groups[3].clone()),
                    l * (y.clone() - v[8].clone()),
                    r * (y.clone() - v[9].clone()),
                ]
                .into_iter()
                .map(|x| s.clone() * x)
                .collect::<Vec<_>>()
            },
        );
        m.create_gate("representative input is the fixed lower endpoint", |m| {
            vec![
                m.query_selector(rep)
                    * (m.query_advice(a[10], Rotation::cur()) - m.query_fixed(lo, Rotation::cur())),
            ]
        });
        // A single shared lookup ties this row's bounds AND its output to a
        // representative row whose public function has been checked by the cubic gate.
        m.lookup_any("shared checked representative", |m| {
            let s = m.query_selector(group);
            let r = m.query_selector(rep);
            vec![
                (s.clone(), r.clone()),
                (
                    s.clone() * m.query_advice(a[0], Rotation::cur()),
                    r.clone() * m.query_fixed(lo, Rotation::cur()),
                ),
                (
                    s.clone() * m.query_advice(a[1], Rotation::cur()),
                    r.clone() * m.query_fixed(hi, Rotation::cur()),
                ),
                (
                    s * m.query_advice(a[11], Rotation::cur()),
                    r * m.query_advice(a[11], Rotation::cur()),
                ),
            ]
        });
        m.create_gate("packed integer inputs inside one interval", |m| {
            let v: Vec<_> = a
                .iter()
                .map(|c| m.query_advice(*c, Rotation::cur()))
                .collect();
            let digit_sum = |start: usize| {
                v[start].clone()
                    + constant(16) * v[start + 1].clone()
                    + constant(256) * v[start + 2].clone()
            };
            let mut checks = vec![];
            for j in 0..LANES {
                checks.push(v[USED_BASE + j].clone() * (v[USED_BASE + j].clone() - constant(1)));
                checks.push(v[X_BASE + j].clone() - v[0].clone() - digit_sum(16 + 6 * j));
                checks.push(v[1].clone() - v[X_BASE + j].clone() - digit_sum(19 + 6 * j));
            }
            checks
                .into_iter()
                .map(|e| m.query_selector(group) * e)
                .collect::<Vec<_>>()
        });
        m.create_gate("unit product at both boundaries", |m| {
            vec![m.query_selector(edge) * (m.query_advice(z[0], Rotation::cur()) - constant(1))]
        });
        // Equal multisets of indexed claims. One running-product step per conversion lane keeps
        // the gate degree bounded. Two transcript challenges follow all routing advice.
        m.create_gate(
            "original and routed position, input, output multisets agree",
            |m| {
                let t = m.query_challenge(theta);
                let g = m.query_challenge(gamma);
                let pack = |p, x, y| p + t.clone() * x + t.clone() * t.clone() * y;
                let mut checks = vec![];
                for j in 0..LANES {
                    let p = m.query_advice(pos[j], Rotation::cur());
                    let y = m.query_advice(a[11], Rotation::cur());
                    let used = m.query_advice(a[USED_BASE + j], Rotation::cur());
                    let mut routed = m.query_selector(group)
                        * used
                        * pack(
                            p.clone(),
                            m.query_advice(a[X_BASE + j], Rotation::cur()),
                            y.clone(),
                        );
                    if j == 0 {
                        routed = routed
                            + m.query_selector(direct)
                                * pack(p, m.query_advice(a[10], Rotation::cur()), y);
                    }
                    let source = if j < PUBLIC_LANES {
                        checks.push(
                            m.query_selector(pubrow)
                                * (m.query_instance(public[j][0], Rotation::cur()) - constant(1)),
                        );
                        m.query_selector(pubrow)
                            * pack(
                                m.query_fixed(first_pos, Rotation::cur()) + constant(j as i64),
                                m.query_instance(public[j][1], Rotation::cur()),
                                m.query_instance(public[j][2], Rotation::cur()),
                            )
                    } else {
                        constant(0)
                    };
                    let next = if j + 1 == LANES {
                        m.query_advice(z[0], Rotation::next())
                    } else {
                        m.query_advice(z[j + 1], Rotation::cur())
                    };
                    checks.push(
                        m.query_selector(active)
                            * (m.query_advice(z[j], Rotation::cur()) * (g.clone() + source)
                                - next * (g.clone() + routed)),
                    );
                }
                checks
            },
        );
        Config {
            a,
            pos,
            z,
            theta,
            gamma,
            q,
            group,
            rep,
            direct,
            active,
            pubrow,
            edge,
            first_pos,
            lo,
            hi,
            tab,
            byte,
        }
    }
    fn synthesize(&self, c: Config, mut lay: impl Layouter<Fr>) -> Result<(), Error> {
        lay.assign_table(
            || "fixed TH coefficients",
            |mut tab| {
                for col in &c.tab {
                    tab.assign_cell(|| "disabled", *col, 0, || Value::known(Fr::ZERO))?;
                }
                for (i, r) in self.case.cells.iter().enumerate() {
                    let vals = [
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
                    ];
                    for (k, v) in vals.into_iter().enumerate() {
                        tab.assign_cell(
                            || "coefficient",
                            c.tab[k],
                            i + 1,
                            || Value::known(field(v)),
                        )?;
                    }
                }
                Ok(())
            },
        )?;
        lay.assign_table(
            || "digits",
            |mut tab| {
                for n in 0..16 {
                    tab.assign_cell(|| "digit", c.byte, n, || Value::known(Fr::from(n as u64)))?;
                }
                Ok(())
            },
        )?;
        let height = self.height();
        let acc = lay
            .get_challenge(c.theta)
            .zip(lay.get_challenge(c.gamma))
            .map(|(t, g)| {
                let pack = |(pos, x, y): (usize, i64, i64)| {
                    g + Fr::from(pos as u64) + t * field(x) + t.square() * field(y)
                };
                let mut inverse: Vec<_> = (0..height * LANES)
                    .map(|n| pack(self.routed(n / LANES, n % LANES)))
                    .collect();
                inverse.iter_mut().batch_invert();
                let mut current = Fr::ONE;
                let mut values = Vec::with_capacity(inverse.len() + 1);
                values.push(current);
                for (idx, inv) in inverse.into_iter().enumerate() {
                    let (row, lane) = (idx / LANES, idx % LANES);
                    let public_index = row * PUBLIC_LANES + lane;
                    let original = if lane < PUBLIC_LANES {
                        self.case
                            .inputs
                            .get(public_index)
                            .map_or((0, 0, 0), |v| (public_index + 1, v.x, v.y))
                    } else {
                        (0, 0, 0)
                    };
                    current *= pack(original) * inv;
                    values.push(current);
                }
                values
            });
        lay.assign_region(
            || "direct, representative and packed conversion rows",
            |mut reg| {
                c.edge.enable(&mut reg, 0)?;
                c.edge.enable(&mut reg, height)?;
                for i in 0..height {
                    c.active.enable(&mut reg, i)?;
                    if i * PUBLIC_LANES < self.case.inputs.len() {
                        c.pubrow.enable(&mut reg, i)?;
                    }
                    {
                        reg.assign_fixed(
                            || "first ordered index",
                            c.first_pos,
                            i,
                            || Value::known(Fr::from((PUBLIC_LANES * i + 1) as u64)),
                        )?;
                    }
                    let mut v = if i < self.formulas() {
                        c.q.enable(&mut reg, i)?;
                        if i < self.bands.len() {
                            let b = self.bands[i];
                            c.rep.enable(&mut reg, i)?;
                            reg.assign_fixed(
                                || "fixed lower",
                                c.lo,
                                i,
                                || Value::known(field(b.lo)),
                            )?;
                            reg.assign_fixed(
                                || "fixed upper",
                                c.hi,
                                i,
                                || Value::known(field(b.hi)),
                            )?;
                            row::<4>(
                                &self.case.cells,
                                &Input {
                                    kind: 1,
                                    x: b.lo,
                                    y: b.y,
                                },
                            )
                        } else {
                            c.direct.enable(&mut reg, i)?;
                            row::<4>(
                                &self.case.cells,
                                &self.case.inputs[self.direct[i - self.bands.len()]],
                            )
                        }
                    } else {
                        c.group.enable(&mut reg, i)?;
                        let group = &self.groups[i - self.formulas()];
                        let b = self.bands[group.band];
                        let mut v = vec![Fr::ZERO; WORK_COLUMNS];
                        v[0] = field(b.lo);
                        v[1] = field(b.hi);
                        v[11] = field(b.y);
                        for (j, slot) in group.slots.iter().enumerate() {
                            v[X_BASE + j] = field(slot.x);
                            v[USED_BASE + j] = Fr::from(u64::from(slot.pos != 0));
                            // A malformed witness yields invalid constraints even if the host is bypassed.
                            for (start, gap) in
                                [(16 + 6 * j, slot.x - b.lo), (19 + 6 * j, b.hi - slot.x)]
                            {
                                for k in 0..3 {
                                    v[start + k] = Fr::from(((gap >> (4 * k)) & 15) as u64);
                                }
                            }
                        }
                        v
                    };
                    v.resize(WORK_COLUMNS, Fr::ZERO);
                    for (col, val) in c.a.iter().zip(v) {
                        reg.assign_advice(|| "work", *col, i, || Value::known(val))?;
                    }
                    for j in 0..LANES {
                        reg.assign_advice(
                            || "position",
                            c.pos[j],
                            i,
                            || Value::known(Fr::from(self.routed(i, j).0 as u64)),
                        )?;
                        reg.assign_advice(
                            || "routing accumulator",
                            c.z[j],
                            i,
                            || acc.as_ref().map(|a| a[LANES * i + j]),
                        )?;
                    }
                }
                reg.assign_advice(
                    || "final routing accumulator",
                    c.z[0],
                    height,
                    || acc.as_ref().map(|a| a[LANES * height]),
                )?;
                Ok(())
            },
        )
    }
}
fn public(inputs: &[Input]) -> Vec<Vec<Fr>> {
    assert_eq!(inputs.len() % PUBLIC_LANES, 0);
    let mut cols = vec![Vec::new(); 3 * PUBLIC_LANES];
    for (i, v) in inputs.iter().enumerate() {
        for (k, n) in [v.kind, v.x, v.y].into_iter().enumerate() {
            cols[(i % PUBLIC_LANES) * 3 + k].push(field(n));
        }
    }
    cols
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let case: Case = serde_json::from_slice(&fs::read(&args[2])?)?;
    let pubv = public(&case.inputs);
    let out = Path::new(&args[3]);
    if args[1] == "verify" {
        let params = ParamsKZG::<Bn256>::read_custom(
            &mut fs::File::open(&args[4])?,
            SerdeFormat::Processed,
        )?;
        let vk = VerifyingKey::<G1Affine>::read::<_, Mixed>(
            &mut fs::File::open(out.join("vk.bin"))?,
            SerdeFormat::Processed,
        )?;
        let proof = fs::read(out.join("formal.proof"))?;
        verify(&params, &vk, &proof, &pubv)?;
        verify(&params, &vk, &fs::read(out.join("warmup.proof"))?, &pubv)?;
        for i in [0, 1, case.inputs.len() - 1] {
            for j in 0..3 {
                let mut bad = pubv.clone();
                bad[(i % PUBLIC_LANES) * 3 + j][i / PUBLIC_LANES] += Fr::ONE;
                assert!(verify(&params, &vk, &proof, &bad).is_err());
            }
        }
        fs::write(
            out.join("verification.json"),
            r#"{"passed":true,"formal_proofs":1,"altered_public_claims_rejected":9}"#,
        )?;
        return Ok(());
    }
    let m = Mixed::new(case);

    let k = (m.height() + 64)
        .max(m.case.inputs.len() / PUBLIC_LANES + 64)
        .next_power_of_two()
        .trailing_zeros();
    assert_eq!(
        (m.bands.len(), m.direct.len(), m.groups.len(), k),
        (718, 6247, 1159, 13)
    );
    if args[1] == "audit" {
        let mut pubv = pubv;
        for c in &mut pubv {
            c.resize(m.height(), Fr::ZERO);
        }
        MockProver::run(k, &m, pubv.clone())?.assert_satisfied();
        for what in [
            "duplicate position",
            "outside interval",
            "wrong public output",
            "exchanged original positions",
        ] {
            let mut bad = m.clone();
            let mut p = pubv.clone();
            match what {
                "duplicate position" => {
                    bad.groups[0].slots[0].pos = bad.groups[0].slots[1].pos;
                }
                "outside interval" => {
                    let slot = &mut bad.groups[0].slots[0];
                    slot.x = bad.bands[0].hi + 1;
                    let i = slot.pos - 1;
                    p[(i % PUBLIC_LANES) * 3 + 1][i / PUBLIC_LANES] = field(slot.x);
                    bad.case.inputs[i].x = slot.x;
                }
                "wrong public output" => {
                    let i = m.groups[0].slots[0].pos - 1;
                    p[(i % PUBLIC_LANES) * 3 + 2][i / PUBLIC_LANES] += Fr::ONE;
                    bad.case.inputs[i].y += 1;
                }
                _ => {
                    let i = bad.groups[0].slots[0].pos;
                    let j = bad.groups.last().unwrap().slots[0].pos;
                    bad.groups[0].slots[0].pos = j;
                    bad.groups.last_mut().unwrap().slots[0].pos = i;
                }
            }
            assert!(
                MockProver::run(k, &bad, p)?.verify().is_err(),
                "accepted {what}"
            );
            println!("rejected {what}");
        }
        return Ok(());
    }
    let params =
        ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&args[4])?, SerdeFormat::Processed)?;
    assert_eq!(params.k(), k);
    assert_eq!(args[1], "bench");
    fs::create_dir(out)?;
    let vk = keygen_vk(&params, &m)?;
    let pk = keygen_pk(&params, vk, &m)?;
    pk.get_vk().write(
        &mut fs::File::create(out.join("vk.bin"))?,
        SerdeFormat::Processed,
    )?;
    let inst: Vec<_> = pubv.iter().map(Vec::as_slice).collect();
    for name in ["warmup", "formal"] {
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);
        let now = Instant::now();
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
            std::slice::from_ref(&m),
            &[&inst],
            OsRng,
            &mut transcript,
        )?;
        let bytes = transcript.finalize();
        let elapsed = now.elapsed().as_secs_f64();
        fs::write(out.join(format!("{name}.proof")), bytes)?;
        if name == "formal" {
            let mut cs = ConstraintSystem::default();
            Mixed::configure(&mut cs);
            fs::write(
                out.join("timing.json"),
                serde_json::to_vec_pretty(
                    &json!({"total_prove_seconds":elapsed,"k":k,"domain_rows":1usize<<k,"inputs":m.case.inputs.len(),"representatives":m.bands.len(),"direct":m.direct.len(),"packed_group_rows":m.groups.len(),"work_rows":m.height(),"advice_columns":cs.num_advice_columns(),"degree":cs.degree(),"lookup_arguments":cs.lookups().len()}),
                )?,
            )?;
            println!(
                "all {} positions, {} work rows, {elapsed:.4}s",
                m.case.inputs.len(),
                m.height()
            );
        }
    }
    Ok(())
}
