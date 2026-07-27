use ff::PrimeField;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Error, Expression, Instance, Selector,
        TableColumn,
    },
    poly::Rotation,
};
use std::marker::PhantomData;

use crate::{i64_to_field, u64_to_field, LutRow, WitnessRow, BIAS, SCALE_STEP};

#[derive(Clone, Debug)]
pub struct PackedSlotConfig {
    pub q_activation: Selector,
    pub q_lookup: Selector,
    pub q_range: Selector,
    pub q_remainder_range: Selector,
    pub instance_input: Column<Instance>,
    pub instance_output: Column<Instance>,
    pub adv_input: Column<Advice>,
    pub adv_index: Column<Advice>,
    pub adv_offset: Column<Advice>,
    pub adv_output: Column<Advice>,
    pub adv_remainder: Column<Advice>,
    pub adv_v_l: Column<Advice>,
    pub adv_m_l: Column<Advice>,
    pub adv_v_r: Column<Advice>,
    pub adv_m_r: Column<Advice>,
    pub adv_rem_byte0: Column<Advice>,
    pub adv_rem_byte1: Column<Advice>,
    pub adv_rem_byte2: Column<Advice>,
    pub adv_rem_byte3: Column<Advice>,
}

#[derive(Clone, Debug)]
pub struct FullCircuitPackedConfig {
    pub slots: Vec<PackedSlotConfig>,
    pub tab_idx: TableColumn,
    pub tab_v_l: TableColumn,
    pub tab_m_l: TableColumn,
    pub tab_v_r: TableColumn,
    pub tab_m_r: TableColumn,
    pub tab_byte: TableColumn,
}

pub struct FullCircuitPacked<F: PrimeField, const PACKED_SLOTS: usize> {
    pub lut_data: Vec<LutRow>,
    pub witness_data: Vec<Option<WitnessRow>>,
    pub _marker: PhantomData<F>,
}

impl<F: PrimeField, const PACKED_SLOTS: usize> FullCircuitPacked<F, PACKED_SLOTS> {
    pub fn new(lut_data: Vec<LutRow>, witness_data: Vec<Option<WitnessRow>>) -> Self {
        Self {
            lut_data,
            witness_data,
            _marker: PhantomData,
        }
    }
}

impl<F: PrimeField, const PACKED_SLOTS: usize> Circuit<F> for FullCircuitPacked<F, PACKED_SLOTS> {
    type Config = FullCircuitPackedConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            lut_data: self.lut_data.clone(),
            witness_data: vec![None; self.witness_data.len()],
            _marker: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        let tab_idx = meta.lookup_table_column();
        let tab_v_l = meta.lookup_table_column();
        let tab_m_l = meta.lookup_table_column();
        let tab_v_r = meta.lookup_table_column();
        let tab_m_r = meta.lookup_table_column();
        let tab_byte = meta.lookup_table_column();
        let mut slots = Vec::with_capacity(PACKED_SLOTS);

        for _ in 0..PACKED_SLOTS {
            let instance_input = meta.instance_column();
            let instance_output = meta.instance_column();
            let adv_input = meta.advice_column();
            let adv_index = meta.advice_column();
            let adv_offset = meta.advice_column();
            let adv_output = meta.advice_column();
            let adv_remainder = meta.advice_column();
            let adv_v_l = meta.advice_column();
            let adv_m_l = meta.advice_column();
            let adv_v_r = meta.advice_column();
            let adv_m_r = meta.advice_column();
            let adv_rem_byte0 = meta.advice_column();
            let adv_rem_byte1 = meta.advice_column();
            let adv_rem_byte2 = meta.advice_column();
            let adv_rem_byte3 = meta.advice_column();
            let q_activation = meta.selector();
            let q_lookup = meta.complex_selector();
            let q_range = meta.complex_selector();
            let q_remainder_range = meta.complex_selector();

            meta.enable_equality(instance_input);
            meta.enable_equality(instance_output);
            meta.enable_equality(adv_input);
            meta.enable_equality(adv_output);

            let slot = PackedSlotConfig {
                q_activation,
                q_lookup,
                q_range,
                q_remainder_range,
                instance_input,
                instance_output,
                adv_input,
                adv_index,
                adv_offset,
                adv_output,
                adv_remainder,
                adv_v_l,
                adv_m_l,
                adv_v_r,
                adv_m_r,
                adv_rem_byte0,
                adv_rem_byte1,
                adv_rem_byte2,
                adv_rem_byte3,
            };

            meta.lookup("packed LUT lookup", |meta| {
                let s = meta.query_selector(slot.q_lookup);
                let idx = meta.query_advice(slot.adv_index, Rotation::cur());
                let v_l = meta.query_advice(slot.adv_v_l, Rotation::cur());
                let m_l = meta.query_advice(slot.adv_m_l, Rotation::cur());
                let v_r = meta.query_advice(slot.adv_v_r, Rotation::cur());
                let m_r = meta.query_advice(slot.adv_m_r, Rotation::cur());
                vec![
                    (s.clone() * idx, tab_idx),
                    (s.clone() * v_l, tab_v_l),
                    (s.clone() * m_l, tab_m_l),
                    (s.clone() * v_r, tab_v_r),
                    (s * m_r, tab_m_r),
                ]
            });

            meta.lookup("packed offset range", |meta| {
                let s = meta.query_selector(slot.q_range);
                let offset = meta.query_advice(slot.adv_offset, Rotation::cur());
                vec![(s * offset, tab_byte)]
            });

            meta.lookup("packed remainder limb 0", |meta| {
                let s = meta.query_selector(slot.q_remainder_range);
                let limb = meta.query_advice(slot.adv_rem_byte0, Rotation::cur());
                vec![(s * limb, tab_byte)]
            });
            meta.lookup("packed remainder limb 1", |meta| {
                let s = meta.query_selector(slot.q_remainder_range);
                let limb = meta.query_advice(slot.adv_rem_byte1, Rotation::cur());
                vec![(s * limb, tab_byte)]
            });
            meta.lookup("packed remainder limb 2", |meta| {
                let s = meta.query_selector(slot.q_remainder_range);
                let limb = meta.query_advice(slot.adv_rem_byte2, Rotation::cur());
                vec![(s * limb, tab_byte)]
            });
            meta.lookup("packed remainder limb 3", |meta| {
                let s = meta.query_selector(slot.q_remainder_range);
                let limb = meta.query_advice(slot.adv_rem_byte3, Rotation::cur());
                vec![(s * limb, tab_byte)]
            });

            meta.create_gate("packed remainder decomposition", |meta| {
                let s = meta.query_selector(slot.q_remainder_range);
                let remainder = meta.query_advice(slot.adv_remainder, Rotation::cur());
                let byte0 = meta.query_advice(slot.adv_rem_byte0, Rotation::cur());
                let byte1 = meta.query_advice(slot.adv_rem_byte1, Rotation::cur());
                let byte2 = meta.query_advice(slot.adv_rem_byte2, Rotation::cur());
                let byte3 = meta.query_advice(slot.adv_rem_byte3, Rotation::cur());
                let base = Expression::Constant(F::from_u128(SCALE_STEP as u128));
                let base_sq = base.clone() * base.clone();
                let base_3 = base_sq.clone() * base.clone();
                let recomposed = byte0 + byte1 * base.clone() + byte2 * base_sq + byte3 * base_3;
                vec![s * (remainder - recomposed)]
            });

            meta.create_gate("packed input decomposition", |meta| {
                let s = meta.query_selector(slot.q_activation);
                let input = meta.query_advice(slot.adv_input, Rotation::cur());
                let index = meta.query_advice(slot.adv_index, Rotation::cur());
                let offset = meta.query_advice(slot.adv_offset, Rotation::cur());
                let bias = Expression::Constant(F::from_u128(BIAS as u128));
                let step = Expression::Constant(F::from_u128(SCALE_STEP as u128));
                vec![s * ((input + bias) - (index * step + offset))]
            });

            meta.create_gate("packed Hermite interpolation", |meta| {
                let s = meta.query_selector(slot.q_activation);
                let output = meta.query_advice(slot.adv_output, Rotation::cur());
                let remainder = meta.query_advice(slot.adv_remainder, Rotation::cur());
                let offset = meta.query_advice(slot.adv_offset, Rotation::cur());
                let v_l = meta.query_advice(slot.adv_v_l, Rotation::cur());
                let m_l = meta.query_advice(slot.adv_m_l, Rotation::cur());
                let v_r = meta.query_advice(slot.adv_v_r, Rotation::cur());
                let m_r = meta.query_advice(slot.adv_m_r, Rotation::cur());
                let step = Expression::Constant(F::from_u128(SCALE_STEP as u128));
                let two = Expression::Constant(F::from_u128(2));
                let three = Expression::Constant(F::from_u128(3));
                let step_sq = step.clone() * step.clone();
                let step_3 = step_sq.clone() * step.clone();
                let step_4 = step_3.clone() * step.clone();
                let d = offset;
                let d2 = d.clone() * d.clone();
                let d3 = d2.clone() * d.clone();
                let h00 = d3.clone() * two.clone() - d2.clone() * step.clone() * three.clone()
                    + step_3.clone();
                let h01 = d2.clone() * step.clone() * three.clone() - d3.clone() * two.clone();
                let poly_l = d3.clone() - d2.clone() * step.clone() * two.clone()
                    + d.clone() * step_sq.clone();
                let poly_r = d3 - d2 * step.clone();
                let rhs = v_l * step.clone() * h00
                    + v_r * step.clone() * h01
                    + m_l * poly_l
                    + m_r * poly_r;
                let lhs_with_remainder = output * step_4 + remainder;
                vec![s * (lhs_with_remainder - rhs)]
            });

            slots.push(slot);
        }

        FullCircuitPackedConfig {
            slots,
            tab_idx,
            tab_v_l,
            tab_m_l,
            tab_v_r,
            tab_m_r,
            tab_byte,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<F>,
    ) -> Result<(), Error> {
        layouter.assign_table(
            || "Load LUT",
            |mut table| {
                for (i, row) in self.lut_data.iter().enumerate() {
                    table.assign_cell(
                        || "idx",
                        config.tab_idx,
                        i,
                        || Value::known(F::from_u128(row.index as u128)),
                    )?;
                    table.assign_cell(
                        || "v_l",
                        config.tab_v_l,
                        i,
                        || Value::known(i64_to_field::<F>(row.fixed_val_l)),
                    )?;
                    table.assign_cell(
                        || "m_l",
                        config.tab_m_l,
                        i,
                        || Value::known(i64_to_field::<F>(row.fixed_slope_l)),
                    )?;
                    table.assign_cell(
                        || "v_r",
                        config.tab_v_r,
                        i,
                        || Value::known(i64_to_field::<F>(row.fixed_val_r)),
                    )?;
                    table.assign_cell(
                        || "m_r",
                        config.tab_m_r,
                        i,
                        || Value::known(i64_to_field::<F>(row.fixed_slope_r)),
                    )?;
                }
                Ok(())
            },
        )?;

        layouter.assign_table(
            || "Load Range Check Table",
            |mut table| {
                for i in 0..(SCALE_STEP as usize) {
                    table.assign_cell(
                        || "val",
                        config.tab_byte,
                        i,
                        || Value::known(F::from_u128(i as u128)),
                    )?;
                }
                Ok(())
            },
        )?;

        let packed_rows = (self.witness_data.len() + PACKED_SLOTS - 1) / PACKED_SLOTS;
        let (input_cells, output_cells) = layouter.assign_region(
            || "Packed Witness Logic",
            |mut region| {
                let mut input_cells = vec![Vec::new(); PACKED_SLOTS];
                let mut output_cells = vec![Vec::new(); PACKED_SLOTS];

                for row_idx in 0..packed_rows {
                    for slot_idx in 0..PACKED_SLOTS {
                        let witness_idx = row_idx * PACKED_SLOTS + slot_idx;
                        let Some(Some(row)) = self.witness_data.get(witness_idx) else {
                            continue;
                        };

                        let slot = &config.slots[slot_idx];
                        slot.q_activation.enable(&mut region, row_idx)?;
                        slot.q_lookup.enable(&mut region, row_idx)?;
                        slot.q_range.enable(&mut region, row_idx)?;
                        slot.q_remainder_range.enable(&mut region, row_idx)?;

                        let out = row.hermite_output_int;
                        let rem = row.hermite_remainder_int;
                        let base = SCALE_STEP as u64;
                        let limb0 = rem % base;
                        let limb1 = (rem / base) % base;
                        let limb2 = (rem / (base * base)) % base;
                        let limb3 = (rem / (base * base * base)) % base;

                        let input_cell = region.assign_advice(
                            || "input",
                            slot.adv_input,
                            row_idx,
                            || Value::known(i64_to_field::<F>(row.input_int)),
                        )?;
                        input_cells[slot_idx].push(input_cell.cell());
                        region.assign_advice(
                            || "idx",
                            slot.adv_index,
                            row_idx,
                            || Value::known(F::from_u128(row.index as u128)),
                        )?;
                        region.assign_advice(
                            || "offset",
                            slot.adv_offset,
                            row_idx,
                            || Value::known(F::from_u128(row.offset as u128)),
                        )?;
                        region.assign_advice(
                            || "v_l",
                            slot.adv_v_l,
                            row_idx,
                            || Value::known(i64_to_field::<F>(row.v_l)),
                        )?;
                        region.assign_advice(
                            || "m_l",
                            slot.adv_m_l,
                            row_idx,
                            || Value::known(i64_to_field::<F>(row.m_l)),
                        )?;
                        region.assign_advice(
                            || "v_r",
                            slot.adv_v_r,
                            row_idx,
                            || Value::known(i64_to_field::<F>(row.v_r)),
                        )?;
                        region.assign_advice(
                            || "m_r",
                            slot.adv_m_r,
                            row_idx,
                            || Value::known(i64_to_field::<F>(row.m_r)),
                        )?;
                        let output_cell = region.assign_advice(
                            || "output",
                            slot.adv_output,
                            row_idx,
                            || Value::known(i64_to_field::<F>(out)),
                        )?;
                        output_cells[slot_idx].push(output_cell.cell());
                        region.assign_advice(
                            || "remainder",
                            slot.adv_remainder,
                            row_idx,
                            || Value::known(u64_to_field::<F>(rem)),
                        )?;
                        region.assign_advice(
                            || "rem_byte0",
                            slot.adv_rem_byte0,
                            row_idx,
                            || Value::known(F::from_u128(limb0 as u128)),
                        )?;
                        region.assign_advice(
                            || "rem_byte1",
                            slot.adv_rem_byte1,
                            row_idx,
                            || Value::known(F::from_u128(limb1 as u128)),
                        )?;
                        region.assign_advice(
                            || "rem_byte2",
                            slot.adv_rem_byte2,
                            row_idx,
                            || Value::known(F::from_u128(limb2 as u128)),
                        )?;
                        region.assign_advice(
                            || "rem_byte3",
                            slot.adv_rem_byte3,
                            row_idx,
                            || Value::known(F::from_u128(limb3 as u128)),
                        )?;
                    }
                }

                Ok((input_cells, output_cells))
            },
        )?;

        for slot_idx in 0..PACKED_SLOTS {
            let slot = &config.slots[slot_idx];
            for (instance_row, cell) in input_cells[slot_idx].iter().enumerate() {
                layouter.constrain_instance(*cell, slot.instance_input, instance_row)?;
            }
            for (instance_row, cell) in output_cells[slot_idx].iter().enumerate() {
                layouter.constrain_instance(*cell, slot.instance_output, instance_row)?;
            }
        }

        Ok(())
    }
}

pub type FullCircuitPacked2<F> = FullCircuitPacked<F, 2>;
pub type FullCircuitPacked4<F> = FullCircuitPacked<F, 4>;
pub type FullCircuitPacked8<F> = FullCircuitPacked<F, 8>;
pub type FullCircuitPacked16<F> = FullCircuitPacked<F, 16>;
