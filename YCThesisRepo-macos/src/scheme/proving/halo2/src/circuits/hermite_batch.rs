use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    halo2curves::bn256::Fr,
    plonk::{Circuit, Column, ConstraintSystem, Error, Instance},
};
use serde::Deserialize;

use super::{
    hermite::{
        minimum_capacity, Cell, HermiteCircuit, HermiteConfig, HermiteTables, Parameters,
        Representative, Settings,
    },
    public_io::PublicIo,
};

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct BatchRow {
    input: i64,
    index: u64,
    offset: u64,
    output: i64,
    remainder: i128,
}

#[derive(Clone, Debug)]
pub struct HermiteBatchCircuit {
    hermite: HermiteCircuit,
    rows: Vec<Option<Representative>>,
    activation_slots: usize,
    public_slots: usize,
    layout_used_rows: usize,
}

#[derive(Clone, Debug)]
pub struct HermiteBatchConfig {
    tables: HermiteTables,
    hermite: Vec<HermiteConfig>,
    public: Vec<[Column<Instance>; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchParameters {
    hermite: Parameters,
    activation_slots: usize,
    public_slots: usize,
}

impl BatchParameters {
    pub fn public_layout(
        settings: Settings,
        first: Cell,
        activation_slots: usize,
        public_slots: usize,
    ) -> Self {
        Self {
            hermite: Parameters::for_table(settings, first),
            activation_slots,
            public_slots,
        }
    }
}

impl Default for BatchParameters {
    fn default() -> Self {
        Self {
            hermite: Parameters::default(),
            activation_slots: 1,
            public_slots: 1,
        }
    }
}

impl HermiteBatchCircuit {
    pub fn new(
        settings: Settings,
        cells: Vec<Cell>,
        rows: Vec<BatchRow>,
    ) -> Result<Self, &'static str> {
        let first = rows.first().ok_or("the Hermite batch is empty")?;
        let hermite =
            HermiteCircuit::new(settings, cells, first.input, first.output, first.remainder)?;
        let rows = rows
            .into_iter()
            .map(|row| {
                let prepared =
                    hermite.prepare_representative(row.input, row.output, row.remainder)?;
                if prepared.position() != (row.index, row.offset) {
                    return Err("the supplied Hermite index or offset disagrees with the input");
                }
                Ok(Some(prepared))
            })
            .collect::<Result<_, &'static str>>()?;
        Ok(Self {
            hermite,
            rows,
            activation_slots: 1,
            public_slots: 1,
            layout_used_rows: 0,
        })
    }

    pub fn with_layout(
        mut self,
        activation_slots: usize,
        public_slots: usize,
        layout_used_rows: usize,
    ) -> Result<Self, &'static str> {
        if !(1..=self.rows.len()).contains(&activation_slots)
            || !(1..=self.rows.len()).contains(&public_slots)
        {
            return Err("the Hermite batch must have valid activation and public slot counts");
        }
        self.activation_slots = activation_slots;
        self.public_slots = public_slots;
        self.layout_used_rows = layout_used_rows;
        Ok(self)
    }

    pub fn public_instances(&self) -> Result<Vec<Vec<Fr>>, &'static str> {
        let mut columns = vec![Vec::new(); 2 * self.public_slots];
        for (index, row) in self.rows.iter().enumerate() {
            let [input, output] = row
                .ok_or("a Hermite batch witness is required")?
                .public_pair();
            let slot = index % self.public_slots;
            columns[2 * slot].push(input);
            columns[2 * slot + 1].push(output);
        }
        Ok(columns)
    }

    pub fn capacity(&self) -> Result<(u32, usize), String> {
        let mut meta = ConstraintSystem::default();
        Self::configure_with_params(&mut meta, self.params());
        let rows = self
            .rows
            .len()
            .div_ceil(self.activation_slots)
            .max(self.rows.len().div_ceil(self.public_slots))
            .max(self.layout_used_rows);
        minimum_capacity(&meta, rows, self.hermite.table_rows()?)
    }
}

impl Circuit<Fr> for HermiteBatchCircuit {
    type Config = HermiteBatchConfig;
    type FloorPlanner = SimpleFloorPlanner;
    type Params = BatchParameters;

    fn without_witnesses(&self) -> Self {
        Self {
            hermite: self.hermite.without_witnesses(),
            rows: vec![None; self.rows.len()],
            ..self.clone()
        }
    }

    fn params(&self) -> Self::Params {
        BatchParameters {
            hermite: self.hermite.params(),
            activation_slots: self.activation_slots,
            public_slots: self.public_slots,
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        Self::configure_with_params(meta, BatchParameters::default())
    }

    fn configure_with_params(
        meta: &mut ConstraintSystem<Fr>,
        params: Self::Params,
    ) -> Self::Config {
        let tables = HermiteTables::configure(meta);
        let hermite = (0..params.activation_slots)
            .map(|_| HermiteConfig::configure(meta, params.hermite, tables, false))
            .collect();
        let public = PublicIo::configure(meta, params.public_slots);
        HermiteBatchConfig {
            tables,
            hermite,
            public,
        }
    }

    fn synthesize(&self, cfg: Self::Config, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
        self.hermite.load_tables(cfg.tables, &mut layouter)?;
        let rows = layouter.assign_region(
            || "ordered Hermite rows",
            |mut region| {
                self.rows
                    .iter()
                    .enumerate()
                    .map(|(index, row)| {
                        let witness = row.map(Value::known).unwrap_or_else(Value::unknown);
                        self.hermite.assign_representative(
                            &cfg.hermite[index % self.activation_slots],
                            &mut region,
                            index / self.activation_slots,
                            witness,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        for (position, [input, output]) in rows.into_iter().enumerate() {
            let (row, slot) = (position / self.public_slots, position % self.public_slots);
            layouter.constrain_instance(input.cell(), cfg.public[slot][0], row)?;
            layouter.constrain_instance(output.cell(), cfg.public[slot][1], row)?;
        }
        Ok(())
    }
}
