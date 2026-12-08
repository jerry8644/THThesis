use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::{bn256::Fr, ff::PrimeField},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Error, Expression, Instance, Selector,
        TableColumn,
    },
    poly::Rotation,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Settings {
    pub start: i64,
    pub stop: i64,
    pub width: u64,
    pub input_scale: u64,
    pub output_scale: u64,
    pub coefficient_scale: u128,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Cell {
    left: i64,
    right: i64,
    width: u64,
    left_value: i64,
    left_slope: i64,
    right_value: i64,
    right_slope: i64,
}

impl Cell {
    fn coefficients(self) -> [i64; 4] {
        [
            self.left_value,
            self.left_slope,
            self.right_value,
            self.right_slope,
        ]
    }
}

#[derive(Clone, Copy, Debug)]
struct Representative {
    input: i64,
    index: u64,
    offset: u64,
    coefficients: [i64; 4],
    output: i64,
    remainder: i128,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Parameters {
    start: i64,
    width: u64,
    first_coefficients: [i64; 4],
}

#[derive(Clone, Debug)]
pub struct HermiteCircuit {
    parameters: Parameters,
    denominator: i128,
    cells: Vec<Cell>,
    representative: Option<Representative>,
}

#[derive(Clone, Debug)]
pub struct HermiteConfig {
    enabled: Selector,
    public: Column<Instance>,
    input: Column<Advice>,
    index: Column<Advice>,
    offset: Column<Advice>,
    coefficients: [Column<Advice>; 4],
    output: Column<Advice>,
    remainder: Column<Advice>,
    digits: [Column<Advice>; 4],
    coefficient_table: [TableColumn; 5],
    digit_table: TableColumn,
}

#[derive(Debug, Serialize)]
pub struct Check {
    pub input_int: i64,
    pub cell_index: u64,
    pub offset: u64,
    pub coefficients: [i64; 4],
    pub output: i64,
    pub remainder: i128,
    pub denominator: i128,
    pub usable_rows: usize,
    pub single_representative_rows: usize,
    pub layout_used_rows: usize,
}

impl HermiteCircuit {
    pub fn new(
        settings: Settings,
        cells: Vec<Cell>,
        input: i64,
        output: i64,
        remainder: i128,
    ) -> Result<Self, &'static str> {
        let width = i128::from(settings.width);
        if width == 0
            || settings.input_scale == 0
            || settings.input_scale != settings.output_scale
            || settings.coefficient_scale != u128::from(settings.width).pow(2)
        {
            return Err("YC Hermite requires equal positive input and output scales and coefficient_scale = width^2");
        }
        let denominator = width
            .checked_pow(4)
            .ok_or("the Hermite denominator is too large")?;
        let first = cells.first().ok_or("the Hermite table is empty")?;
        let mut left = i128::from(settings.start);
        let mut max_value = 0;
        let mut max_slope = 0;
        for cell in &cells {
            if i128::from(cell.left) != left
                || i128::from(cell.right) != left + width
                || cell.width != settings.width
            {
                return Err("the Hermite cells must follow the configured start and width");
            }
            left += width;
            let [lv, ls, rv, rs] = cell.coefficients().map(|value| i128::from(value).abs());
            max_value = max_value.max(lv).max(rv);
            max_slope = max_slope.max(ls).max(rs);
        }
        if left != i128::from(settings.stop) {
            return Err("the Hermite table does not end at the configured upper bound");
        }
        // The two value weights sum to width^3 and the slope weights are at
        // most width^3 in magnitude. Bound the numerator to i128. The signed
        // i64 public output times D plus a bounded remainder fits in 191 bits,
        // so the equality cannot wrap in the BN254 scalar field.
        let slope_bound = (denominator / width).checked_mul(2 * max_slope);
        denominator
            .checked_mul(max_value)
            .zip(slope_bound)
            .and_then(|(value_bound, slope_bound)| value_bound.checked_add(slope_bound))
            .ok_or("the Hermite numerator is too large")?;

        let distance = i128::from(input) - i128::from(settings.start);
        let index = usize::try_from(distance.div_euclid(width))
            .map_err(|_| "representative input is outside the Hermite table")?;
        let cell = cells
            .get(index)
            .ok_or("representative input is outside the Hermite table")?;
        let parameters = Parameters {
            start: settings.start,
            width: settings.width,
            first_coefficients: first.coefficients(),
        };
        let representative = Representative {
            input,
            index: index as u64,
            offset: distance.rem_euclid(width) as u64,
            coefficients: cell.coefficients(),
            output,
            remainder,
        };
        Ok(Self {
            parameters,
            denominator,
            cells,
            representative: Some(representative),
        })
    }

    pub fn check(&self, k: u32, layout_used_rows: usize) -> Result<Check, String> {
        let row = self
            .representative
            .ok_or("a representative witness is required")?;
        let mut meta = ConstraintSystem::default();
        Self::configure_with_params(&mut meta, self.params());
        let domain_rows = 1_usize
            .checked_shl(k)
            .filter(|rows| k <= Fr::S && *rows >= meta.minimum_rows())
            .ok_or_else(|| format!("k={k} cannot support this Halo2 configuration"))?;
        let usable_rows = domain_rows - (meta.blinding_factors() + 1);
        let width =
            usize::try_from(self.parameters.width).map_err(|_| "the range table is too large")?;
        let single_representative_rows = width.max(self.cells.len()).max(2);
        let required = single_representative_rows.max(layout_used_rows);
        if required > usable_rows {
            return Err(format!(
                "k={k} provides {usable_rows} usable rows, but {required} are required"
            ));
        }
        let public = vec![vec![
            signed_field(row.input.into()),
            signed_field(row.output.into()),
        ]];
        let prover = MockProver::run(k, self, public).map_err(|error| error.to_string())?;
        debug_assert_eq!(prover.usable_rows().end, usable_rows);
        prover.verify().map_err(|failures| {
            format!(
                "YC Hermite constraints rejected the representative: {}",
                failures[0]
            )
        })?;
        Ok(Check {
            input_int: row.input,
            cell_index: row.index,
            offset: row.offset,
            coefficients: row.coefficients,
            output: row.output,
            remainder: row.remainder,
            denominator: self.denominator,
            usable_rows,
            single_representative_rows,
            layout_used_rows,
        })
    }
}

impl Circuit<Fr> for HermiteCircuit {
    type Config = HermiteConfig;
    type FloorPlanner = SimpleFloorPlanner;
    type Params = Parameters;

    fn without_witnesses(&self) -> Self {
        Self {
            representative: None,
            ..self.clone()
        }
    }

    fn params(&self) -> Self::Params {
        self.parameters
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        Self::configure_with_params(meta, Parameters::default())
    }

    fn configure_with_params(
        meta: &mut ConstraintSystem<Fr>,
        params: Self::Params,
    ) -> Self::Config {
        let cfg = HermiteConfig {
            enabled: meta.complex_selector(),
            public: meta.instance_column(),
            input: meta.advice_column(),
            index: meta.advice_column(),
            offset: meta.advice_column(),
            coefficients: std::array::from_fn(|_| meta.advice_column()),
            output: meta.advice_column(),
            remainder: meta.advice_column(),
            digits: std::array::from_fn(|_| meta.advice_column()),
            coefficient_table: std::array::from_fn(|_| meta.lookup_table_column()),
            digit_table: meta.lookup_table_column(),
        };
        meta.enable_equality(cfg.public);
        meta.enable_equality(cfg.input);
        meta.enable_equality(cfg.output);
        let step = Expression::Constant(Fr::from(params.width));
        let bias = Expression::Constant(signed_field(-i128::from(params.start)));

        // YC input decomposition and shared range table for offset and digits.
        meta.create_gate("input decomposition", |meta| {
            let q = meta.query_selector(cfg.enabled);
            let input = meta.query_advice(cfg.input, Rotation::cur());
            let index = meta.query_advice(cfg.index, Rotation::cur());
            let offset = meta.query_advice(cfg.offset, Rotation::cur());
            vec![q * (input + bias - index * step.clone() - offset)]
        });
        for column in [cfg.offset].into_iter().chain(cfg.digits) {
            meta.lookup("offset or remainder digit", |meta| {
                vec![(
                    meta.query_selector(cfg.enabled) * meta.query_advice(column, Rotation::cur()),
                    cfg.digit_table,
                )]
            });
        }

        // YC five-column lookup. Inactive rows query the true first table entry,
        // so the configured input range may start at a nonzero activation value.
        meta.lookup("5-tuple lookup", |meta| {
            let q = meta.query_selector(cfg.enabled);
            let inactive = Expression::Constant(Fr::from(1)) - q.clone();
            let mut pairs = vec![(
                q.clone() * meta.query_advice(cfg.index, Rotation::cur()),
                cfg.coefficient_table[0],
            )];
            for ((column, table), fallback) in cfg
                .coefficients
                .into_iter()
                .zip(&cfg.coefficient_table[1..])
                .zip(params.first_coefficients)
            {
                let coefficient = meta.query_advice(column, Rotation::cur());
                pairs.push((
                    q.clone() * coefficient + inactive.clone() * signed_field(fallback.into()),
                    *table,
                ));
            }
            pairs
        });

        // YC's expanded Hermite cubic and quotient equation.
        meta.create_gate("hermite interpolation", |meta| {
            let q = meta.query_selector(cfg.enabled);
            let d = meta.query_advice(cfg.offset, Rotation::cur());
            let [v_l, m_l, v_r, m_r] = cfg
                .coefficients
                .map(|column| meta.query_advice(column, Rotation::cur()));
            let output = meta.query_advice(cfg.output, Rotation::cur());
            let remainder = meta.query_advice(cfg.remainder, Rotation::cur());
            let step_sq = step.clone() * step.clone();
            let step_3 = step_sq.clone() * step.clone();
            let step_4 = step_3.clone() * step.clone();
            let d2 = d.clone() * d.clone();
            let d3 = d2.clone() * d.clone();
            let h00 = d3.clone() * Fr::from(2) - d2.clone() * step.clone() * Fr::from(3) + step_3;
            let h01 = d2.clone() * step.clone() * Fr::from(3) - d3.clone() * Fr::from(2);
            let poly_l = d3.clone() - d2.clone() * step.clone() * Fr::from(2) + d * step_sq;
            let poly_r = d3 - d2 * step.clone();
            let rhs =
                v_l * step.clone() * h00 + v_r * step.clone() * h01 + m_l * poly_l + m_r * poly_r;
            vec![q * (output * step_4 + remainder - rhs)]
        });

        // Four base-width digits give exactly 0 <= remainder < width^4.
        meta.create_gate("remainder decomposition", |meta| {
            let q = meta.query_selector(cfg.enabled);
            let remainder = meta.query_advice(cfg.remainder, Rotation::cur());
            let [r0, r1, r2, r3] = cfg
                .digits
                .map(|column| meta.query_advice(column, Rotation::cur()));
            let reconstructed = r0 + step.clone() * (r1 + step.clone() * (r2 + step * r3));
            vec![q * (remainder - reconstructed)]
        });
        cfg
    }

    fn synthesize(&self, cfg: Self::Config, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
        layouter.assign_table(
            || "YC Hermite coefficients",
            |mut table| {
                for (index, cell) in self.cells.iter().enumerate() {
                    let [lv, ls, rv, rs] = cell.coefficients().map(i128::from);
                    for (column, value) in
                        cfg.coefficient_table
                            .into_iter()
                            .zip([index as i128, lv, ls, rv, rs])
                    {
                        table.assign_cell(
                            || "coefficient table field",
                            column,
                            index,
                            || Value::known(signed_field(value)),
                        )?;
                    }
                }
                Ok(())
            },
        )?;
        layouter.assign_table(
            || "offset and remainder digits",
            |mut table| {
                for digit in 0..self.parameters.width {
                    table.assign_cell(
                        || "digit",
                        cfg.digit_table,
                        digit as usize,
                        || Value::known(Fr::from(digit)),
                    )?;
                }
                Ok(())
            },
        )?;

        let witness = self
            .representative
            .map(Value::known)
            .unwrap_or_else(Value::unknown);
        let (input, output) = layouter.assign_region(
            || "single TH representative",
            |mut region| {
                cfg.enabled.enable(&mut region, 0)?;
                let input = region.assign_advice(
                    || "input",
                    cfg.input,
                    0,
                    || witness.map(|row| signed_field(row.input.into())),
                )?;
                let output = region.assign_advice(
                    || "output",
                    cfg.output,
                    0,
                    || witness.map(|row| signed_field(row.output.into())),
                )?;
                region.assign_advice(
                    || "index",
                    cfg.index,
                    0,
                    || witness.map(|row| Fr::from(row.index)),
                )?;
                region.assign_advice(
                    || "offset",
                    cfg.offset,
                    0,
                    || witness.map(|row| Fr::from(row.offset)),
                )?;
                region.assign_advice(
                    || "remainder",
                    cfg.remainder,
                    0,
                    || witness.map(|row| signed_field(row.remainder)),
                )?;
                for (index, column) in cfg.coefficients.into_iter().enumerate() {
                    region.assign_advice(
                        || "coefficient",
                        column,
                        0,
                        || witness.map(|row| signed_field(row.coefficients[index].into())),
                    )?;
                }
                let width = i128::from(self.parameters.width);
                let digits = witness.map(|row| remainder_digits(row.remainder, width));
                for (index, column) in cfg.digits.into_iter().enumerate() {
                    region.assign_advice(
                        || "remainder digit",
                        column,
                        0,
                        || digits.map(|digits| signed_field(digits[index])),
                    )?;
                }
                Ok((input, output))
            },
        )?;
        layouter.constrain_instance(input.cell(), cfg.public, 0)?;
        layouter.constrain_instance(output.cell(), cfg.public, 1)
    }
}

fn remainder_digits(mut remainder: i128, width: i128) -> [i128; 4] {
    let mut digits = [0; 4];
    for digit in &mut digits[..3] {
        *digit = remainder.rem_euclid(width);
        remainder = remainder.div_euclid(width);
    }
    digits[3] = remainder;
    digits
}

fn signed_field(value: i128) -> Fr {
    let magnitude = Fr::from_u128(value.unsigned_abs());
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}
