use std::collections::BTreeMap;

use halo2_proofs::{
    circuit::Layouter,
    halo2curves::bn256::Fr,
    plonk::{Column, ConstraintSystem, Error, Instance},
};
use serde::Deserialize;

use super::hermite::{signed_field, ActivationCells};

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct PublicPair {
    pub input: i64,
    pub output: i64,
}

#[derive(Debug, Deserialize)]
pub struct PublicLayout {
    slots: usize,
    inputs: Vec<i64>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Source {
    Representative(usize),
    Conversion(usize),
}

#[derive(Clone, Debug)]
pub(super) struct PublicIo {
    pub(super) slots: usize,
    sources: Vec<Source>,
}

impl PublicIo {
    pub(super) fn new(
        layout: PublicLayout,
        sources: impl Iterator<Item = (i64, Source)>,
    ) -> Result<Self, &'static str> {
        if layout.slots == 0 || layout.inputs.is_empty() || layout.slots > layout.inputs.len() {
            return Err("the public layout must have original inputs and a valid slot count");
        }
        let mut by_input = BTreeMap::new();
        for (input, source) in sources {
            if by_input.insert(input, (source, false)).is_some() {
                return Err("a public input must have exactly one verified source");
            }
        }
        let mut ordered_sources = Vec::with_capacity(layout.inputs.len());
        for input in layout.inputs {
            let (source, used) = by_input
                .get_mut(&input)
                .ok_or("an original public position has no verified source")?;
            *used = true;
            ordered_sources.push(*source);
        }
        if by_input.values().any(|(_, used)| !used) {
            return Err("each representative and conversion must have an original public position");
        }
        Ok(Self {
            slots: layout.slots,
            sources: ordered_sources,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.sources.len()
    }

    pub(super) fn rows(&self) -> usize {
        self.len().div_ceil(self.slots)
    }

    pub(super) fn instances(&self, pairs: &[PublicPair]) -> Result<Vec<Vec<Fr>>, &'static str> {
        if pairs.len() != self.len() {
            return Err("the public pair count must match the original position count");
        }
        pack_public_pairs(pairs, self.slots)
    }

    pub(super) fn configure(
        meta: &mut ConstraintSystem<Fr>,
        slots: usize,
    ) -> Vec<[Column<Instance>; 2]> {
        (0..slots)
            .map(|_| {
                let columns = [meta.instance_column(), meta.instance_column()];
                for column in columns {
                    meta.enable_equality(column);
                }
                columns
            })
            .collect()
    }

    pub(super) fn bind(
        &self,
        layouter: &mut impl Layouter<Fr>,
        columns: &[[Column<Instance>; 2]],
        representatives: &[ActivationCells],
        conversions: &[ActivationCells],
    ) -> Result<(), Error> {
        for (index, source) in self.sources.iter().enumerate() {
            let [input, output] = match *source {
                Source::Representative(source) => &representatives[source],
                Source::Conversion(source) => &conversions[source],
            };
            let (row, slot) = (index / self.slots, index % self.slots);
            layouter.constrain_instance(input.cell(), columns[slot][0], row)?;
            layouter.constrain_instance(output.cell(), columns[slot][1], row)?;
        }
        Ok(())
    }
}

pub fn pack_public_pairs(pairs: &[PublicPair], slots: usize) -> Result<Vec<Vec<Fr>>, &'static str> {
    if !(1..=pairs.len()).contains(&slots) {
        return Err(
            "the public slot count is incompatible with the number of input and output pairs",
        );
    }
    let mut columns = vec![Vec::new(); 2 * slots];
    for (index, pair) in pairs.iter().enumerate() {
        let slot = index % slots;
        columns[2 * slot].push(signed_field(pair.input.into()));
        columns[2 * slot + 1].push(signed_field(pair.output.into()));
    }
    Ok(columns)
}
