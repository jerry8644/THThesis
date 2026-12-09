use halo2_proofs::{
    circuit::{AssignedCell, Layouter, Region, SimpleFloorPlanner, Value},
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
pub(super) struct Representative {
    pub(super) input: i64,
    index: u64,
    offset: u64,
    coefficients: [i64; 4],
    output: i64,
    remainder: i128,
}

impl Representative {
    pub(super) fn position(self) -> (u64, u64) {
        (self.index, self.offset)
    }

    pub(super) fn public_pair(self) -> [Fr; 2] {
        [
            signed_field(self.input.into()),
            signed_field(self.output.into()),
        ]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Parameters {
    start: i64,
    width: u64,
    first_coefficients: [i64; 4],
}

impl Parameters {
    pub(super) fn for_table(settings: Settings, first: Cell) -> Self {
        Self {
            start: settings.start,
            width: settings.width,
            first_coefficients: first.coefficients(),
        }
    }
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
    pub(super) public: Option<Column<Instance>>,
    input: Column<Advice>,
    index: Column<Advice>,
    offset: Column<Advice>,
    coefficients: [Column<Advice>; 4],
    output: Column<Advice>,
    remainder: Column<Advice>,
    digits: [Column<Advice>; 4],
    tables: HermiteTables,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HermiteTables {
    coefficients: [TableColumn; 5],
    pub(super) digits: TableColumn,
}

impl HermiteTables {
    pub(super) fn configure(meta: &mut ConstraintSystem<Fr>) -> Self {
        Self {
            coefficients: std::array::from_fn(|_| meta.lookup_table_column()),
            digits: meta.lookup_table_column(),
        }
    }
}

pub(super) type ActivationCells = [AssignedCell<Fr, Fr>; 2];

#[derive(Debug, Serialize)]
pub struct Check {
    pub k: u32,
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

        let parameters = Parameters::for_table(settings, *first);
        let mut circuit = Self {
            parameters,
            denominator,
            cells,
            representative: None,
        };
        circuit.representative = Some(circuit.prepare_representative(input, output, remainder)?);
        Ok(circuit)
    }

    pub(super) fn prepare_representative(
        &self,
        input: i64,
        output: i64,
        remainder: i128,
    ) -> Result<Representative, &'static str> {
        let width = i128::from(self.parameters.width);
        let distance = i128::from(input) - i128::from(self.parameters.start);
        let index = usize::try_from(distance.div_euclid(width))
            .map_err(|_| "representative input is outside the Hermite table")?;
        let cell = self
            .cells
            .get(index)
            .ok_or("representative input is outside the Hermite table")?;
        Ok(Representative {
            input,
            index: index as u64,
            offset: distance.rem_euclid(width) as u64,
            coefficients: cell.coefficients(),
            output,
            remainder,
        })
    }

    pub(super) fn table_rows(&self) -> Result<usize, &'static str> {
        let width =
            usize::try_from(self.parameters.width).map_err(|_| "the range table is too large")?;
        Ok(width.max(self.cells.len()))
    }

    pub(super) fn reference_output(&self, input: i64) -> Result<(u64, i128), &'static str> {
        let row = self.prepare_representative(input, 0, 0)?;
        let width = i128::from(self.parameters.width);
        let offset = i128::from(row.offset);
        let remaining = width - offset;
        let [lv, ls, rv, rs] = row.coefficients.map(i128::from);
        let left_weight = remaining.pow(2) * (width + 2 * offset);
        let right_weight = offset.pow(2) * (width + 2 * remaining);
        let values = width * (lv * left_weight + rv * right_weight);
        let slopes = ls * offset * remaining.pow(2) - rs * offset.pow(2) * remaining;
        Ok((row.index, (values + slopes).div_euclid(self.denominator)))
    }

    pub fn check(&self, layout_used_rows: usize) -> Result<Check, String> {
        let row = self
            .representative
            .ok_or("a representative witness is required")?;
        let mut meta = ConstraintSystem::default();
        Self::configure_with_params(&mut meta, self.params());
        let lookup_rows = self.table_rows()?;
        let single_representative_rows = lookup_rows.max(2);
        let required = single_representative_rows.max(layout_used_rows);
        let (k, usable_rows) = minimum_capacity(&meta, required, lookup_rows)?;
        let public = vec![row.public_pair().to_vec()];
        let prover = MockProver::run(k, self, public).map_err(|error| error.to_string())?;
        debug_assert_eq!(prover.usable_rows().end, usable_rows);
        prover.verify().map_err(|failures| {
            format!(
                "YC Hermite constraints rejected the representative: {}",
                failures[0]
            )
        })?;
        Ok(Check {
            k,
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
        let tables = HermiteTables::configure(meta);
        HermiteConfig::configure(meta, params, tables, true)
    }

    fn synthesize(&self, cfg: Self::Config, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
        self.load_tables(cfg.tables, &mut layouter)?;
        let witness = self
            .representative
            .map(Value::known)
            .unwrap_or_else(Value::unknown);
        let [input, output] = layouter.assign_region(
            || "single representative",
            |mut region| self.assign_representative(&cfg, &mut region, 0, witness),
        )?;
        let public = cfg.public.ok_or(Error::Synthesis)?;
        layouter.constrain_instance(input.cell(), public, 0)?;
        layouter.constrain_instance(output.cell(), public, 1)
    }
}

impl HermiteConfig {
    pub(super) fn configure(
        meta: &mut ConstraintSystem<Fr>,
        params: Parameters,
        tables: HermiteTables,
        public: bool,
    ) -> Self {
        let cfg = HermiteConfig {
            enabled: meta.complex_selector(),
            public: public.then(|| meta.instance_column()),
            input: meta.advice_column(),
            index: meta.advice_column(),
            offset: meta.advice_column(),
            coefficients: std::array::from_fn(|_| meta.advice_column()),
            output: meta.advice_column(),
            remainder: meta.advice_column(),
            digits: std::array::from_fn(|_| meta.advice_column()),
            tables,
        };
        if let Some(public) = cfg.public {
            meta.enable_equality(public);
        }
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
                    cfg.tables.digits,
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
                cfg.tables.coefficients[0],
            )];
            for ((column, table), fallback) in cfg
                .coefficients
                .into_iter()
                .zip(&cfg.tables.coefficients[1..])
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
}

impl HermiteCircuit {
    pub(super) fn load_tables(
        &self,
        tables: HermiteTables,
        layouter: &mut impl Layouter<Fr>,
    ) -> Result<(), Error> {
        layouter.assign_table(
            || "YC Hermite coefficients",
            |mut table| {
                for (index, cell) in self.cells.iter().enumerate() {
                    let [lv, ls, rv, rs] = cell.coefficients().map(i128::from);
                    for (column, value) in
                        tables
                            .coefficients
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
                        tables.digits,
                        digit as usize,
                        || Value::known(Fr::from(digit)),
                    )?;
                }
                Ok(())
            },
        )
    }

    pub(super) fn assign_representative(
        &self,
        cfg: &HermiteConfig,
        region: &mut Region<'_, Fr>,
        row: usize,
        witness: Value<Representative>,
    ) -> Result<ActivationCells, Error> {
        cfg.enabled.enable(region, row)?;
        let input = region.assign_advice(
            || "input",
            cfg.input,
            row,
            || witness.map(|row| signed_field(row.input.into())),
        )?;
        let output = region.assign_advice(
            || "output",
            cfg.output,
            row,
            || witness.map(|row| signed_field(row.output.into())),
        )?;
        region.assign_advice(
            || "index",
            cfg.index,
            row,
            || witness.map(|row| Fr::from(row.index)),
        )?;
        region.assign_advice(
            || "offset",
            cfg.offset,
            row,
            || witness.map(|row| Fr::from(row.offset)),
        )?;
        region.assign_advice(
            || "remainder",
            cfg.remainder,
            row,
            || witness.map(|row| signed_field(row.remainder)),
        )?;
        for (index, column) in cfg.coefficients.into_iter().enumerate() {
            region.assign_advice(
                || "coefficient",
                column,
                row,
                || witness.map(|row| signed_field(row.coefficients[index].into())),
            )?;
        }
        let width = i128::from(self.parameters.width);
        let digits = witness.map(|row| remainder_digits(row.remainder, width));
        for (index, column) in cfg.digits.into_iter().enumerate() {
            region.assign_advice(
                || "remainder digit",
                column,
                row,
                || digits.map(|digits| signed_field(digits[index])),
            )?;
        }
        Ok([input, output])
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

pub(super) fn minimum_capacity(
    meta: &ConstraintSystem<Fr>,
    required: usize,
    lookup_rows: usize,
) -> Result<(u32, usize), String> {
    let reserved = meta.blinding_factors() + 1;
    // Halo2 starts filling each lookup table at its first unused row.
    let domain_rows = lookup_rows
        .checked_add(1)
        .and_then(|rows| required.max(rows).checked_add(reserved))
        .and_then(|rows| rows.max(meta.minimum_rows()).checked_next_power_of_two())
        .filter(|rows| rows.trailing_zeros() <= Fr::S)
        .ok_or_else(|| {
            format!("the required {required} data rows and {lookup_rows} lookup rows exceed Halo2 capacity")
        })?;
    Ok((domain_rows.trailing_zeros(), domain_rows - reserved))
}

pub(super) fn signed_field(value: i128) -> Fr {
    let magnitude = Fr::from_u128(value.unsigned_abs());
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}
