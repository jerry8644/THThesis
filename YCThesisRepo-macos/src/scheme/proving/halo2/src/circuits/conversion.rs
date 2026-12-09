use std::collections::BTreeMap;

use halo2_proofs::{
    circuit::{Layouter, Region, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::Fr,
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Error, Fixed, Instance, Selector, TableColumn,
    },
    poly::Rotation,
};
use serde::{Deserialize, Serialize};

use super::hermite::{
    minimum_capacity, signed_field, ActivationCells, Cell, HermiteCircuit, HermiteConfig,
    HermiteTables, Parameters, Representative, Settings,
};
use super::public_io::{PublicIo, PublicLayout, PublicPair, Source};

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct ConversionRange {
    start: i64,
    end: i64,
    representative: i64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct ConversionInput {
    range_id: usize,
    input: i64,
    representative: i64,
    output: i64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct RepresentativeInput {
    input: i64,
    output: i64,
    remainder: i128,
}

#[derive(Debug, Deserialize)]
pub struct ConversionBatch {
    representative_slots: usize,
    conversion_slots: usize,
    representatives: Vec<RepresentativeInput>,
    ranges: Vec<ConversionRange>,
    conversions: Vec<ConversionInput>,
}

#[derive(Clone, Copy, Debug)]
struct Conversion {
    range_id: usize,
    representative_index: usize,
    witness: Option<ConversionInput>,
}

#[derive(Clone, Debug)]
pub struct ConversionCircuit {
    hermite: HermiteCircuit,
    representative_slots: usize,
    conversion_slots: usize,
    representatives: Vec<Option<Representative>>,
    ranges: Vec<ConversionRange>,
    conversions: Vec<Conversion>,
    public_io: Option<PublicIo>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ConversionParameters {
    hermite: Parameters,
    representative_slots: usize,
    conversion_slots: usize,
    public_slots: usize,
}

impl ConversionParameters {
    pub fn public_layout(
        settings: Settings,
        first: Cell,
        representative_slots: usize,
        conversion_slots: usize,
        public_slots: usize,
    ) -> Self {
        Self {
            hermite: Parameters::for_table(settings, first),
            representative_slots,
            conversion_slots,
            public_slots,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConversionConfig {
    hermite_tables: HermiteTables,
    hermite: Vec<HermiteConfig>,
    range_table: [TableColumn; 4],
    conversions: Vec<ConversionSlot>,
    public_io: Vec<[Column<Instance>; 2]>,
}

#[derive(Clone, Debug)]
struct ConversionSlot {
    enabled: Selector,
    range_id: Column<Fixed>,
    start: Column<Advice>,
    end: Column<Advice>,
    representative: Column<Advice>,
    input: Column<Advice>,
    output: Column<Advice>,
    offset: Column<Advice>,
    remaining: Column<Advice>,
}

#[derive(Debug, Serialize)]
pub struct ConversionCheck {
    pub k: u32,
    pub representatives: usize,
    pub ranges: usize,
    pub conversions: usize,
    pub conversion_rows: usize,
    pub range_table_rows: usize,
    pub usable_rows: usize,
    pub layout_used_rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub public_positions: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_positions: Option<usize>,
}

impl ConversionCircuit {
    pub fn new(
        settings: Settings,
        cells: Vec<Cell>,
        batch: ConversionBatch,
    ) -> Result<Self, &'static str> {
        let first = batch
            .representatives
            .first()
            .ok_or("a conversion batch requires a representative")?;
        if batch.representative_slots == 0 || batch.conversion_slots == 0 {
            return Err("the conversion layout must have positive slot counts");
        }
        let hermite =
            HermiteCircuit::new(settings, cells, first.input, first.output, first.remainder)?;
        let mut representative_indices = BTreeMap::new();
        let mut representatives = Vec::with_capacity(batch.representatives.len());
        for row in batch.representatives {
            if representative_indices
                .insert(row.input, representatives.len())
                .is_some()
            {
                return Err("each Hermite representative must be assigned once");
            }
            representatives.push(Some(hermite.prepare_representative(
                row.input,
                row.output,
                row.remainder,
            )?));
        }

        let mut range_representatives = Vec::with_capacity(batch.ranges.len());
        for range in &batch.ranges {
            let span = i128::from(range.end) - i128::from(range.start);
            if !(0..i128::from(settings.width)).contains(&span) {
                return Err("a fixed conversion range exceeds the shared range table");
            }
            let representative_index = *representative_indices
                .get(&range.representative)
                .ok_or("a fixed range refers to a missing Hermite representative")?;
            let expected = hermite.reference_output(range.representative)?;
            for input in range.start..=range.end {
                if hermite.reference_output(input)? != expected {
                    return Err("a fixed range must stay in the representative's cell and share its Hermite output");
                }
            }
            range_representatives.push(representative_index);
        }
        let conversions = batch
            .conversions
            .into_iter()
            .map(|row| {
                let representative_index = *range_representatives
                    .get(row.range_id)
                    .ok_or("a conversion refers to an unknown fixed range")?;
                Ok(Conversion {
                    range_id: row.range_id,
                    representative_index,
                    witness: Some(row),
                })
            })
            .collect::<Result<_, &'static str>>()?;
        Ok(Self {
            hermite,
            representatives,
            ranges: batch.ranges,
            conversions,
            representative_slots: batch.representative_slots,
            conversion_slots: batch.conversion_slots,
            public_io: None,
        })
    }

    pub fn with_public_io(mut self, layout: PublicLayout) -> Result<Self, &'static str> {
        let representatives = self.representatives.iter().enumerate().map(|(index, row)| {
            let row =
                row.ok_or("a representative witness is required to build the public layout")?;
            Ok((row.input, Source::Representative(index)))
        });
        let conversions = self
            .conversions
            .iter()
            .enumerate()
            .map(|(index, conversion)| {
                let row = conversion
                    .witness
                    .ok_or("a conversion witness is required to build the public layout")?;
                Ok((row.input, Source::Conversion(index)))
            });
        let sources = representatives
            .chain(conversions)
            .collect::<Result<Vec<_>, &'static str>>()?;
        self.public_io = Some(PublicIo::new(layout, sources.into_iter())?);
        Ok(self)
    }

    pub fn public_instances(&self, pairs: &[PublicPair]) -> Result<Vec<Vec<Fr>>, &'static str> {
        self.public_io
            .as_ref()
            .ok_or("a public position layout is required")?
            .instances(pairs)
    }

    pub fn check_public_io(
        &self,
        layout_used_rows: usize,
        pairs: &[PublicPair],
    ) -> Result<ConversionCheck, String> {
        self.check_instances(layout_used_rows, self.public_instances(pairs)?)
    }

    pub fn check(&self, layout_used_rows: usize) -> Result<ConversionCheck, String> {
        if self.public_io.is_some() {
            return Err("the public position layout requires public input and output pairs".into());
        }
        let mut public = vec![Vec::new(); self.representative_slots];
        for (index, row) in self.representatives.iter().enumerate() {
            let row = row.ok_or("a representative witness is required")?;
            public[index % self.representative_slots].extend(row.public_pair());
        }
        self.check_instances(layout_used_rows, public)
    }

    pub fn capacity(&self, layout_used_rows: usize) -> Result<(u32, usize), String> {
        let mut meta = ConstraintSystem::default();
        Self::configure_with_params(&mut meta, self.params());
        let representative_rows = self
            .representatives
            .len()
            .div_ceil(self.representative_slots);
        let conversion_rows = self.conversions.len().div_ceil(self.conversion_slots);
        let range_table_rows = self.ranges.len() + 1;
        let instance_rows = self
            .public_io
            .as_ref()
            .map_or(2 * representative_rows, PublicIo::rows);
        let required = [
            representative_rows,
            instance_rows,
            conversion_rows,
            layout_used_rows,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let lookup_rows = range_table_rows.max(self.hermite.table_rows()?);
        minimum_capacity(&meta, required, lookup_rows)
    }

    fn check_instances(
        &self,
        layout_used_rows: usize,
        public: Vec<Vec<Fr>>,
    ) -> Result<ConversionCheck, String> {
        let (k, usable_rows) = self.capacity(layout_used_rows)?;
        let conversion_rows = self.conversions.len().div_ceil(self.conversion_slots);
        let range_table_rows = self.ranges.len() + 1;
        let prover = MockProver::run(k, self, public).map_err(|error| error.to_string())?;
        debug_assert_eq!(prover.usable_rows().end, usable_rows);
        prover.verify().map_err(|failures| {
            format!("conversion constraints rejected the batch: {}", failures[0])
        })?;
        Ok(ConversionCheck {
            k,
            representatives: self.representatives.len(),
            ranges: self.ranges.len(),
            conversions: self.conversions.len(),
            conversion_rows,
            range_table_rows,
            usable_rows,
            layout_used_rows,
            public_positions: self.public_io.as_ref().map(PublicIo::len),
            duplicate_positions: self
                .public_io
                .as_ref()
                .map(|io| io.len() - self.representatives.len() - self.conversions.len()),
        })
    }
}

impl Circuit<Fr> for ConversionCircuit {
    type Config = ConversionConfig;
    type FloorPlanner = SimpleFloorPlanner;
    type Params = ConversionParameters;

    fn without_witnesses(&self) -> Self {
        let mut circuit = self.clone();
        circuit.hermite = self.hermite.without_witnesses();
        circuit.representatives.fill(None);
        for row in &mut circuit.conversions {
            row.witness = None;
        }
        circuit
    }

    fn params(&self) -> Self::Params {
        ConversionParameters {
            hermite: self.hermite.params(),
            representative_slots: self.representative_slots,
            conversion_slots: self.conversion_slots,
            public_slots: self.public_io.as_ref().map_or(0, |io| io.slots),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        Self::configure_with_params(meta, ConversionParameters::default())
    }

    fn configure_with_params(
        meta: &mut ConstraintSystem<Fr>,
        params: Self::Params,
    ) -> Self::Config {
        let hermite_tables = HermiteTables::configure(meta);
        let hermite = (0..params.representative_slots)
            .map(|_| {
                HermiteConfig::configure(
                    meta,
                    params.hermite,
                    hermite_tables,
                    params.public_slots == 0,
                )
            })
            .collect();
        let range_table = std::array::from_fn(|_| meta.lookup_table_column());
        let conversions = (0..params.conversion_slots)
            .map(|_| ConversionSlot::configure(meta, range_table, hermite_tables.digits))
            .collect();
        let public_io = PublicIo::configure(meta, params.public_slots);
        ConversionConfig {
            hermite_tables,
            hermite,
            range_table,
            conversions,
            public_io,
        }
    }

    fn synthesize(&self, cfg: Self::Config, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
        self.hermite
            .load_tables(cfg.hermite_tables, &mut layouter)?;
        layouter.assign_table(
            || "fixed conversion subranges",
            |mut table| {
                for (column, value) in cfg.range_table.into_iter().zip([0; 4]) {
                    table.assign_cell(
                        || "inactive conversion",
                        column,
                        0,
                        || Value::known(Fr::from(value)),
                    )?;
                }
                for (index, range) in self.ranges.iter().enumerate() {
                    let values = [
                        index as i128 + 1,
                        range.start.into(),
                        range.end.into(),
                        range.representative.into(),
                    ];
                    for (column, value) in cfg.range_table.into_iter().zip(values) {
                        table.assign_cell(
                            || "fixed range field",
                            column,
                            index + 1,
                            || Value::known(signed_field(value)),
                        )?;
                    }
                }
                Ok(())
            },
        )?;

        let representatives = layouter.assign_region(
            || "Hermite representatives",
            |mut region| {
                self.representatives
                    .iter()
                    .enumerate()
                    .map(|(index, witness)| {
                        let (row, slot) = (
                            index / self.representative_slots,
                            index % self.representative_slots,
                        );
                        let witness = witness.map(Value::known).unwrap_or_else(Value::unknown);
                        self.hermite.assign_representative(
                            &cfg.hermite[slot],
                            &mut region,
                            row,
                            witness,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        let conversions = layouter.assign_region(
            || "converted inputs",
            |mut region| {
                let mut assigned = Vec::with_capacity(self.conversions.len());
                for (index, conversion) in self.conversions.iter().enumerate() {
                    let (row, slot) =
                        (index / self.conversion_slots, index % self.conversion_slots);
                    let range = self.ranges[conversion.range_id];
                    assigned.push(cfg.conversions[slot].assign(
                        &mut region,
                        row,
                        conversion,
                        range,
                        &representatives[conversion.representative_index],
                    )?);
                }
                Ok(assigned)
            },
        )?;

        if let Some(public_io) = &self.public_io {
            return public_io.bind(
                &mut layouter,
                &cfg.public_io,
                &representatives,
                &conversions,
            );
        }
        for (index, [input, output]) in representatives.iter().enumerate() {
            let (row, slot) = (
                index / self.representative_slots,
                index % self.representative_slots,
            );
            let public = cfg.hermite[slot].public.ok_or(Error::Synthesis)?;
            layouter.constrain_instance(input.cell(), public, 2 * row)?;
            layouter.constrain_instance(output.cell(), public, 2 * row + 1)?;
        }
        Ok(())
    }
}

impl ConversionSlot {
    fn configure(
        meta: &mut ConstraintSystem<Fr>,
        range_table: [TableColumn; 4],
        digits: TableColumn,
    ) -> Self {
        let slot = Self {
            enabled: meta.complex_selector(),
            range_id: meta.fixed_column(),
            start: meta.advice_column(),
            end: meta.advice_column(),
            representative: meta.advice_column(),
            input: meta.advice_column(),
            output: meta.advice_column(),
            offset: meta.advice_column(),
            remaining: meta.advice_column(),
        };
        meta.enable_equality(slot.representative);
        meta.enable_equality(slot.input);
        meta.enable_equality(slot.output);
        meta.lookup("fixed conversion range and representative", |meta| {
            let q = meta.query_selector(slot.enabled);
            let range_id = meta.query_fixed(slot.range_id, Rotation::cur());
            let mut pairs = vec![(q.clone() * range_id, range_table[0])];
            let advice = [slot.start, slot.end, slot.representative];
            pairs.extend(
                advice
                    .into_iter()
                    .zip(&range_table[1..])
                    .map(|(column, table)| {
                        let field = meta.query_advice(column, Rotation::cur());
                        (q.clone() * field, *table)
                    }),
            );
            pairs
        });
        for column in [slot.offset, slot.remaining] {
            meta.lookup("conversion range distance", |meta| {
                vec![(
                    meta.query_selector(slot.enabled) * meta.query_advice(column, Rotation::cur()),
                    digits,
                )]
            });
        }
        meta.create_gate(
            "conversion input lies between the fixed endpoints",
            |meta| {
                let q = meta.query_selector(slot.enabled);
                let input = meta.query_advice(slot.input, Rotation::cur());
                let start = meta.query_advice(slot.start, Rotation::cur());
                let end = meta.query_advice(slot.end, Rotation::cur());
                let offset = meta.query_advice(slot.offset, Rotation::cur());
                let remaining = meta.query_advice(slot.remaining, Rotation::cur());
                vec![
                    q.clone() * (input.clone() - start - offset),
                    q * (end - input - remaining),
                ]
            },
        );
        slot
    }

    fn assign(
        &self,
        region: &mut Region<'_, Fr>,
        row: usize,
        conversion: &Conversion,
        range: ConversionRange,
        [source_input, source_output]: &ActivationCells,
    ) -> Result<ActivationCells, Error> {
        self.enabled.enable(region, row)?;
        let witness = conversion
            .witness
            .map(Value::known)
            .unwrap_or_else(Value::unknown);
        // Each active row uses a one-based id. Zero is reserved for disabled slots.
        region.assign_fixed(
            || "range id",
            self.range_id,
            row,
            || Value::known(signed_field(conversion.range_id as i128 + 1)),
        )?;
        let endpoints = [
            ("start", self.start, range.start.into()),
            ("end", self.end, range.end.into()),
        ];
        for (name, column, value) in endpoints {
            region.assign_advice(|| name, column, row, || Value::known(signed_field(value)))?;
        }
        let input = witness.map(|item| i128::from(item.input));
        let assigned_input =
            region.assign_advice(|| "input", self.input, row, || input.map(signed_field))?;
        let values = [
            (
                "offset",
                self.offset,
                input.map(|input| input - i128::from(range.start)),
            ),
            (
                "remaining",
                self.remaining,
                input.map(|input| i128::from(range.end) - input),
            ),
        ];
        for (name, column, value) in values {
            region.assign_advice(|| name, column, row, || value.map(signed_field))?;
        }
        let representative = region.assign_advice(
            || "representative input",
            self.representative,
            row,
            || witness.map(|item| signed_field(item.representative.into())),
        )?;
        let output = region.assign_advice(
            || "conversion output",
            self.output,
            row,
            || witness.map(|item| signed_field(item.output.into())),
        )?;
        region.constrain_equal(representative.cell(), source_input.cell())?;
        region.constrain_equal(output.cell(), source_output.cell())?;
        Ok([assigned_input, output])
    }
}
