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

// All tested circuits use the same 34 TH coefficient rows, 718 bands and
// keyed public claims. The search changes only their fixed layout/encoding.
#[derive(Clone, Copy)]
struct Setup {
    lanes: usize,
    ports: usize,
    bits: usize,
    block: usize,
    short: bool,
}
fn setup() -> &'static Setup {
    static SETTINGS: std::sync::OnceLock<Setup> = std::sync::OnceLock::new();
    SETTINGS.get_or_init(|| {
        fn setting(key: &str, default: usize) -> usize {
            std::env::var(key)
                .ok()
                .map(|x| x.parse().expect(key))
                .unwrap_or(default)
        }
        let s = Setup {
            lanes: setting("TH_LANES", 4),
            ports: setting("TH_PORTS", 4),
            bits: setting("TH_BITS", 5),
            block: setting("TH_PRODUCT_BLOCK", 1),
            short: setting("TH_SHORT", 0) != 0,
        };
        assert!(
            (4..=40).contains(&s.lanes)
                && [3, 4, 6, 8].contains(&s.ports)
                && s.ports <= s.lanes
                && s.bits == 5
                && (1..=3).contains(&s.block)
        );
        s
    })
}
const BIAS: i64 = 1 << 19;
impl Setup {
    fn formula_end(&self) -> usize {
        36
    }
    fn group_end(&self) -> usize {
        layout().gaps.last().unwrap().last().unwrap() + 1
    }
    // Use idle formula columns for group x, masks and positions. Formula/direct
    // rows use only position 0, which has one permanent column of its own.
    fn free(&self, i: usize) -> usize {
        if i < 9 {
            2 + i
        } else if i < 13 {
            12 + i - 9
        } else {
            self.group_end() + i - 13
        }
    }
    fn x(&self, j: usize) -> usize {
        self.free(j)
    }
    fn used(&self, j: usize) -> usize {
        self.free(self.lanes + j)
    }
    fn work(&self) -> usize {
        1 + self
            .formula_end()
            .max(self.group_end())
            .max(self.free(3 * self.lanes - 2) + 1)
    }
    fn position(&self, j: usize) -> usize {
        if j == 0 {
            self.work() - 1
        } else {
            self.free(2 * self.lanes + j - 1)
        }
    }
}
// Dmax = 128*122880^3 = 32^8 * 8 * 30^3. The central
// denominator divides Dmax exactly. Represent the normalized remainder in
// these exact radices; every allowed digit combination is strictly below Dmax.
const MAX_DEN: i128 = 128 * 122880_i128 * 122880 * 122880;
const DIGIT_BASES: [usize; 5] = [32, 16, 15, 8, 30];
struct Digits {
    bases: Vec<usize>,
    offset: Vec<usize>,
    output: Vec<usize>,
    rem: Vec<usize>,
    gaps: Vec<Vec<usize>>,
}
fn layout() -> &'static Digits {
    static CACHE: std::sync::OnceLock<Digits> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let required = [
            vec![32, 16, 16, 15],
            vec![32; 4],
            [vec![32; 8], vec![8, 30, 30, 30]].concat(),
        ];
        let mut flat = Vec::new();
        for (g, group) in required.iter().enumerate() {
            for (j, &radix) in group.iter().enumerate() {
                flat.push((g, j, radix));
            }
        }
        flat.sort_by_key(|v| std::cmp::Reverse(v.2));
        let mut groups = required.clone();
        let mut bases = vec![1; 16];
        for (g, j, radix) in flat {
            groups[g][j] = bases.len();
            bases.push(radix);
        }
        let target = if setup().short { 32 } else { 512 };
        let mut gaps = Vec::new();
        let mut cursor = 16;
        for _ in 0..2 * setup().lanes {
            let mut capacity = 1;
            let mut gap = vec![];
            while capacity < target {
                if cursor == bases.len() {
                    bases.push(32);
                }
                capacity *= bases[cursor];
                gap.push(cursor);
                cursor += 1;
            }
            gaps.push(gap);
        }
        let [offset, output, rem] = groups;
        Digits {
            bases,
            offset,
            output,
            rem,
            gaps,
        }
    })
}
fn assign_digits(v: &mut [Fr], cols: &[usize], mut n: i128) {
    for &idx in cols {
        let radix = layout().bases[idx] as i128;
        v[idx] = field(n.rem_euclid(radix) as i64);
        n = n.div_euclid(radix);
    }
}
fn digit_value(v: &[Expression<Fr>], cols: &[usize]) -> Expression<Fr> {
    cols.iter().rev().fold(constant(0), |acc, &idx| {
        acc * constant(layout().bases[idx] as i64) + v[idx].clone()
    })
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
fn row(table: &[Cell], input: &Input) -> Vec<Fr> {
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
    let mut v = vec![Fr::ZERO; setup().work()];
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
    v[12] = field(t).invert().unwrap_or(Fr::ZERO);
    assign_digits(&mut v, &layout().offset, i128::from(t - r * w));
    assign_digits(&mut v, &layout().output, i128::from(y + BIAS));
    let normalized = remainder.to_i128().unwrap() * (MAX_DEN / den.to_i128().unwrap());
    assign_digits(&mut v, &layout().rem, normalized);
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
    slots: Vec<Slot>,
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
        assert_eq!(case.cells.len(), 34);
        for c in &case.cells {
            // With 0<=t/w<=1 the absolute normalized polynomial is bounded by
            // the sum of coefficient magnitudes divided by 128 on the whole cell.
            assert!([512, 122880].contains(&c.width) && c.coefficients.len() == 4);
            assert!(
                c.coefficients.iter().map(|v| v.unsigned_abs()).sum::<u64>()
                    < 128 * (BIAS as u64 - 1)
            );
            assert!(c.left_value.abs() < BIAS && c.right_value.abs() < BIAS);
        }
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
                if x > c.left + 1
                    && bands.last().unwrap().y == y
                    && (!setup().short || x - bands.last().unwrap().lo < 32)
                {
                    bands.last_mut().unwrap().hi = x
                } else {
                    bands.push(Band { lo: x, hi: x, y });
                }
            }
        }
        assert!(
            bands.len() >= 718
                && bands.first().unwrap().lo == -8191
                && bands.last().unwrap().hi == -1
        );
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
            for chunk in bucket.chunks(setup().lanes) {
                let mut slots = vec![
                    Slot {
                        pos: 0,
                        x: bands[band].lo,
                    };
                    setup().lanes
                ];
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
        self.work_rows()
            .max(self.case.inputs.len().div_ceil(setup().ports))
    }
    fn work_rows(&self) -> usize {
        self.formulas() + self.groups.len()
    }
    fn routed(&self, i: usize, j: usize) -> (usize, i64, i64) {
        if i >= self.work_rows() || i < self.bands.len() {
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

    z: Vec<Column<Advice>>,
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
    digits: [TableColumn; 5],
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
        let a: Vec<_> = (0..setup().work()).map(|_| m.advice_column()).collect();

        let public: Vec<[Column<Instance>; 3]> = (0..setup().ports)
            .map(|_| std::array::from_fn(|_| m.instance_column()))
            .collect();
        let tab: Vec<_> = (0..11).map(|_| m.lookup_table_column()).collect();
        let digits: [TableColumn; 5] = std::array::from_fn(|_| m.lookup_table_column());
        let first_pos = m.fixed_column();
        let lo = m.fixed_column();
        let hi = m.fixed_column();
        let theta = m.challenge_usable_after(FirstPhase);
        let gamma = m.challenge_usable_after(FirstPhase);
        let z: Vec<Column<Advice>> = (0..setup().lanes.div_ceil(setup().block))
            .map(|_| m.advice_column_in(SecondPhase))
            .collect();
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
        for idx in 16..setup().formula_end().max(setup().group_end()) {
            m.lookup("bounded radix digit", |m| {
                let mut enabled = constant(0);
                if idx < setup().formula_end() {
                    enabled = enabled + m.query_selector(q);
                }
                if idx < setup().group_end() {
                    enabled = enabled + m.query_selector(group);
                }
                vec![(
                    enabled * m.query_advice(a[idx], Rotation::cur()),
                    digits[DIGIT_BASES
                        .iter()
                        .position(|&r| r == layout().bases[idx])
                        .unwrap()],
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
                let w = v[3].clone();
                let t = v[10].clone() - v[2].clone();
                let y = v[11].clone();
                let l = v[13].clone();
                let r = v[14].clone();
                let inside = v[15].clone();
                let den = constant(128) * w.clone() * w.clone() * w.clone();
                let polynomial = v[4].clone() * w.clone() * w.clone() * w.clone()
                    + v[5].clone() * t.clone() * w.clone() * w.clone()
                    + v[6].clone() * t.clone() * t.clone() * w.clone()
                    + v[7].clone() * t.clone() * t.clone() * t.clone();
                // w is fixed by the main lookup and takes exactly these two values.
                let wide = (w.clone() - constant(512))
                    * Expression::Constant(field(122880 - 512).invert().unwrap());
                let central_ratio = Expression::Constant(field(13824000).invert().unwrap());
                let ratio = wide.clone() + (constant(1) - wide.clone()) * central_ratio;
                let rem = digit_value(&v, &layout().rem);
                vec![
                    digit_value(&v, &layout().offset) - t.clone() + r.clone() * w.clone(),
                    (constant(1) - wide)
                        * (v[layout().offset[2]].clone()
                            + constant(16) * v[layout().offset[3]].clone()),
                    inside.clone() * (t.clone() * v[12].clone() - constant(1)),
                    l.clone() * (l.clone() - constant(1)),
                    r.clone() * (r.clone() - constant(1)),
                    inside.clone() * (inside.clone() - constant(1)),
                    l.clone() + r.clone() + inside.clone() - constant(1),
                    l.clone() * t.clone(),
                    r.clone() * (t.clone() - w.clone()),
                    digit_value(&v, &layout().output) - y.clone() - constant(BIAS),
                    inside * (polynomial - y.clone() * den - ratio * rem),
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
            let mut checks = vec![];
            for j in 0..setup().lanes {
                checks
                    .push(v[setup().used(j)].clone() * (v[setup().used(j)].clone() - constant(1)));
                checks.push(
                    v[setup().x(j)].clone() - v[0].clone() - digit_value(&v, &layout().gaps[2 * j]),
                );
                checks.push(
                    v[1].clone()
                        - v[setup().x(j)].clone()
                        - digit_value(&v, &layout().gaps[2 * j + 1]),
                );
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
                let mut numerator = constant(1);
                let mut denominator = constant(1);
                for j in 0..setup().lanes {
                    let p = m.query_advice(a[setup().position(j)], Rotation::cur());
                    let y = m.query_advice(a[11], Rotation::cur());
                    let used = m.query_advice(a[setup().used(j)], Rotation::cur());
                    let mut routed = m.query_selector(group)
                        * used
                        * pack(
                            p.clone(),
                            m.query_advice(a[setup().x(j)], Rotation::cur()),
                            y.clone(),
                        );
                    if j == 0 {
                        routed = routed
                            + m.query_selector(direct)
                                * pack(p, m.query_advice(a[10], Rotation::cur()), y);
                    }
                    let source = if j < setup().ports {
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
                    numerator = numerator * (g.clone() + source);
                    denominator = denominator * (g.clone() + routed);
                    if (j + 1) % setup().block == 0 || j + 1 == setup().lanes {
                        let b = j / setup().block;
                        let next = if j + 1 == setup().lanes {
                            m.query_advice(z[0], Rotation::next())
                        } else {
                            m.query_advice(z[b + 1], Rotation::cur())
                        };
                        checks.push(
                            m.query_selector(active)
                                * (m.query_advice(z[b], Rotation::cur()) * numerator
                                    - next * denominator),
                        );
                        numerator = constant(1);
                        denominator = constant(1);
                    }
                }
                checks
            },
        );
        Config {
            a,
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
            digits,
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
                for n in 0..32 {
                    for (col, base) in c.digits.iter().zip(DIGIT_BASES) {
                        tab.assign_cell(
                            || "bounded digit",
                            *col,
                            n,
                            || Value::known(field((n % base) as i64)),
                        )?;
                    }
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
                let mut inverse: Vec<_> = (0..height * setup().lanes)
                    .map(|n| pack(self.routed(n / setup().lanes, n % setup().lanes)))
                    .collect();
                inverse.iter_mut().batch_invert();
                let mut current = Fr::ONE;
                let mut values = Vec::with_capacity(inverse.len() + 1);
                values.push(current);
                for (idx, inv) in inverse.into_iter().enumerate() {
                    let (row, lane) = (idx / setup().lanes, idx % setup().lanes);
                    let public_index = row * setup().ports + lane;
                    let original = if lane < setup().ports {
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
                    if i * setup().ports < self.case.inputs.len() {
                        c.pubrow.enable(&mut reg, i)?;
                    }
                    {
                        reg.assign_fixed(
                            || "first ordered index",
                            c.first_pos,
                            i,
                            || Value::known(Fr::from((setup().ports * i + 1) as u64)),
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
                            row(
                                &self.case.cells,
                                &Input {
                                    kind: 1,
                                    x: b.lo,
                                    y: b.y,
                                },
                            )
                        } else {
                            c.direct.enable(&mut reg, i)?;
                            row(
                                &self.case.cells,
                                &self.case.inputs[self.direct[i - self.bands.len()]],
                            )
                        }
                    } else if i < self.work_rows() {
                        c.group.enable(&mut reg, i)?;
                        let group = &self.groups[i - self.formulas()];
                        let b = self.bands[group.band];
                        let mut v = vec![Fr::ZERO; setup().work()];
                        v[0] = field(b.lo);
                        v[1] = field(b.hi);
                        v[11] = field(b.y);
                        for (j, slot) in group.slots.iter().enumerate() {
                            v[setup().x(j)] = field(slot.x);
                            v[setup().used(j)] = Fr::from(u64::from(slot.pos != 0));
                            // A malformed witness yields invalid constraints even if the host is bypassed.
                            assign_digits(&mut v, &layout().gaps[2 * j], i128::from(slot.x - b.lo));
                            assign_digits(
                                &mut v,
                                &layout().gaps[2 * j + 1],
                                i128::from(b.hi - slot.x),
                            );
                        }
                        v
                    } else {
                        vec![Fr::ZERO; setup().work()]
                    };
                    v.resize(setup().work(), Fr::ZERO);
                    for j in 0..setup().lanes {
                        if j == 0 || (i >= self.formulas() && i < self.work_rows()) {
                            v[setup().position(j)] = Fr::from(self.routed(i, j).0 as u64);
                        }
                    }
                    for (col, val) in c.a.iter().zip(v) {
                        reg.assign_advice(|| "work", *col, i, || Value::known(val))?;
                    }
                    for (j, zcol) in c.z.iter().enumerate() {
                        reg.assign_advice(
                            || "routing accumulator",
                            *zcol,
                            i,
                            || {
                                acc.as_ref()
                                    .map(|a| a[setup().lanes * i + j * setup().block])
                            },
                        )?;
                    }
                }
                reg.assign_advice(
                    || "final routing accumulator",
                    c.z[0],
                    height,
                    || acc.as_ref().map(|a| a[setup().lanes * height]),
                )?;
                Ok(())
            },
        )
    }
}
fn public(inputs: &[Input]) -> Vec<Vec<Fr>> {
    assert_eq!(inputs.len() % setup().ports, 0);
    let mut cols = vec![Vec::new(); 3 * setup().ports];
    for (i, v) in inputs.iter().enumerate() {
        for (k, n) in [v.kind, v.x, v.y].into_iter().enumerate() {
            cols[(i % setup().ports) * 3 + k].push(field(n));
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
                bad[(i % setup().ports) * 3 + j][i / setup().ports] += Fr::ONE;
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
        .max(m.case.inputs.len() / setup().ports + 64)
        .next_power_of_two()
        .trailing_zeros();
    assert_eq!((m.direct.len(), k), (6247, 14));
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
                    p[(i % setup().ports) * 3 + 1][i / setup().ports] = field(slot.x);
                    bad.case.inputs[i].x = slot.x;
                }
                "wrong public output" => {
                    let i = m.groups[0].slots[0].pos - 1;
                    p[(i % setup().ports) * 3 + 2][i / setup().ports] += Fr::ONE;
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
                    &json!({"total_prove_seconds":elapsed,"k":k,"domain_rows":1usize<<k,"inputs":m.case.inputs.len(),"representatives":m.bands.len(),"direct":m.direct.len(),"packed_group_rows":m.groups.len(),"work_rows":m.work_rows(),"routing_height":m.height(),"conversion_lanes":setup().lanes,"public_lanes":setup().ports,"radix_bits":setup().bits,"product_block":setup().block,"short_subranges":setup().short,"mixed_radix":true,"advice_columns":cs.num_advice_columns(),"degree":cs.degree(),"lookup_arguments":cs.lookups().len()}),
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

// Exercise the production polynomial constraints with supplied witness values.
// No routing or public-output gate is enabled in these focused arithmetic tests.
#[cfg(test)]
mod arithmetic_tests {
    use super::*;
    #[derive(Clone)]
    struct FormulaRow {
        cells: Vec<Cell>,
        witness: Vec<Fr>,
    }
    impl Circuit<Fr> for FormulaRow {
        type Config = Config;
        type FloorPlanner = SimpleFloorPlanner;
        fn without_witnesses(&self) -> Self {
            self.clone()
        }
        fn configure(cs: &mut ConstraintSystem<Fr>) -> Config {
            Mixed::configure(cs)
        }
        fn synthesize(&self, c: Config, mut lay: impl Layouter<Fr>) -> Result<(), Error> {
            lay.assign_table(
                || "coefficients",
                |mut tab| {
                    for col in c.tab.iter() {
                        tab.assign_cell(|| "disabled", *col, 0, || Value::known(Fr::ZERO))?;
                    }
                    for (i, r) in self.cells.iter().enumerate() {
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
                        for (col, v) in c.tab.iter().zip(vals) {
                            tab.assign_cell(
                                || "coefficient",
                                *col,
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
                    for i in 0..32 {
                        for (col, base) in c.digits.iter().zip(DIGIT_BASES) {
                            tab.assign_cell(
                                || "digit",
                                *col,
                                i,
                                || Value::known(field((i % base) as i64)),
                            )?;
                        }
                    }
                    Ok(())
                },
            )?;
            lay.assign_region(
                || "formula only",
                |mut reg| {
                    c.q.enable(&mut reg, 0)?;
                    for (column, v) in c.a.iter().zip(&self.witness) {
                        reg.assign_advice(|| "formula witness", *column, 0, || Value::known(*v))?;
                    }
                    Ok(())
                },
            )
        }
    }
    #[test]
    fn division_and_endpoints_reject_forged_witnesses() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../output/gelu-gpt2-one-token-reuse-2026-11-24/TH_full_public.json");
        let src: Case = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let passes = |w: Vec<Fr>| {
            MockProver::run(
                7,
                &FormulaRow {
                    cells: src.cells.clone(),
                    witness: w,
                },
                vec![vec![]; 3 * setup().ports],
            )
            .unwrap()
            .verify()
            .is_ok()
        };
        // Interior / endpoint samples in central and both long tail cells.
        for x in [
            -131072, -131071, -8201, -8192, -2046, 0, 1, 1024, 8192, 8193, 131071, 131072,
        ] {
            let c = src
                .cells
                .iter()
                .find(|c| c.left <= x && x <= c.left + c.width)
                .unwrap();
            let t = i128::from(x - c.left);
            let w = i128::from(c.width);
            let numerator = c
                .coefficients
                .iter()
                .enumerate()
                .map(|(i, k)| i128::from(*k) * t.pow(i as u32) * w.pow(3 - i as u32))
                .sum::<i128>();
            let y = if t == 0 {
                c.left_value
            } else if t == w {
                c.right_value
            } else {
                numerator.div_euclid(128 * w * w * w) as i64
            };
            let honest = row(&src.cells, &Input { kind: 1, x, y });
            assert!(passes(honest.clone()), "valid x={x}");
            for forged in [y - 1, y + 1] {
                let mut altered = honest.clone();
                altered[11] = field(forged);
                assign_digits(&mut altered, &layout().output, i128::from(forged + BIAS));
                assert!(
                    !passes(altered),
                    "incorrect quotient accepted x={x},y={forged}"
                );
            }
            if x == 1 {
                // Keep the numerical remainder unchanged but use an illegal digit.
                let mut invalid_digit = honest.clone();
                let digits = &layout().rem;
                invalid_digit[digits[0]] += field(layout().bases[digits[0]] as i64);
                invalid_digit[digits[1]] -= Fr::ONE;
                assert!(!passes(invalid_digit), "out-of-range radix digit accepted");

                // Construct a valid quotient/remainder for this cubic extrapolated
                // past its right edge. Only its narrow-cell bounds disallow it.
                let outside = w + 2;
                let num: i128 = c
                    .coefficients
                    .iter()
                    .enumerate()
                    .map(|(i, k)| i128::from(*k) * outside.pow(i as u32) * w.pow(3 - i as u32))
                    .sum();
                let den = 128 * w.pow(3);
                let (quot, rem) = (num.div_euclid(den), num.rem_euclid(den));
                let mut wrong_cell = honest.clone();
                wrong_cell[10] = field(c.left + outside as i64);
                wrong_cell[11] = field(quot as i64);
                wrong_cell[12] = field(outside as i64).invert().unwrap();
                assign_digits(&mut wrong_cell, &layout().offset, outside);
                assign_digits(&mut wrong_cell, &layout().output, quot + i128::from(BIAS));
                assign_digits(&mut wrong_cell, &layout().rem, rem * (MAX_DEN / den));
                assert!(
                    !passes(wrong_cell),
                    "narrow cell accepted out-of-interval input"
                );
            }
            if t == 0 {
                let mut altered = honest.clone();
                altered[13] = Fr::ZERO;
                altered[15] = Fr::ONE;
                assert!(
                    !passes(altered),
                    "zero offset accepted as an interior point"
                );
            }
        }
    }
}
