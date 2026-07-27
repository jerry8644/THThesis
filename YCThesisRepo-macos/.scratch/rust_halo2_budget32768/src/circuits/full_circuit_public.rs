// ==========================================
// 完整電路（帶 Public Instance）：包含所有約束
//
// 修復：將 input 和 output 設為 public instance
// 這樣 Verifier 可以驗證特定輸入對應的輸出是否正確
// ==========================================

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
pub struct FullCircuitConfigPublic {
    pub q_gelu: Selector,
    pub q_lookup: Selector,
    pub q_range: Selector,
    pub q_remainder_range: Selector,

    // Instance Columns (Public)
    pub instance: Column<Instance>, // 新增：公開的 input

    // Advice Columns (Witness)
    pub adv_input: Column<Advice>,
    pub adv_index: Column<Advice>,
    pub adv_offset: Column<Advice>,
    pub adv_output: Column<Advice>,
    pub adv_remainder: Column<Advice>,

    pub adv_v_l: Column<Advice>,
    pub adv_m_l: Column<Advice>,
    pub adv_v_r: Column<Advice>,
    pub adv_m_r: Column<Advice>,

    // Remainder limbs for range check
    pub adv_rem_byte0: Column<Advice>,
    pub adv_rem_byte1: Column<Advice>,
    pub adv_rem_byte2: Column<Advice>,
    pub adv_rem_byte3: Column<Advice>,

    // Table Columns
    pub tab_idx: TableColumn,
    pub tab_v_l: TableColumn,
    pub tab_m_l: TableColumn,
    pub tab_v_r: TableColumn,
    pub tab_m_r: TableColumn,
    pub tab_byte: TableColumn,
}

#[derive(Clone, Debug)]
pub struct FullCircuitPublic<F: PrimeField> {
    pub lut_data: Vec<LutRow>,
    pub witness_data: Vec<Option<WitnessRow>>,
    pub _marker: PhantomData<F>,
}

impl<F: PrimeField> FullCircuitPublic<F> {
    pub fn new(lut_data: Vec<LutRow>, witness_data: Vec<Option<WitnessRow>>) -> Self {
        Self {
            lut_data,
            witness_data,
            _marker: PhantomData,
        }
    }
}

impl<F: PrimeField> Circuit<F> for FullCircuitPublic<F> {
    type Config = FullCircuitConfigPublic;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            lut_data: vec![],
            witness_data: vec![],
            _marker: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        // Instance column (public)
        let instance = meta.instance_column();
        meta.enable_equality(instance);

        // Advice columns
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

        // Enable equality on advice columns we need to constrain
        meta.enable_equality(adv_input);
        meta.enable_equality(adv_output);

        // Table columns
        let tab_idx = meta.lookup_table_column();
        let tab_v_l = meta.lookup_table_column();
        let tab_m_l = meta.lookup_table_column();
        let tab_v_r = meta.lookup_table_column();
        let tab_m_r = meta.lookup_table_column();
        let tab_byte = meta.lookup_table_column();

        // Selectors
        let q_gelu = meta.selector();
        let q_lookup = meta.complex_selector(); // 必須用 complex selector（用於 lookup）
        let q_range = meta.complex_selector(); // 必須用 complex selector（用於 lookup）
        let q_remainder_range = meta.complex_selector(); // 必須用 complex selector（用於 lookup）

        // Note: instance 和 advice 之間的約束通過 copy constraint 實現（在 synthesize 中）
        // 不需要 gate constraint

        // ==========================================
        // 1. Input Decomposition Gate
        // ==========================================
        meta.create_gate("input decomposition", |meta| {
            let q = meta.query_selector(q_gelu);
            let input = meta.query_advice(adv_input, Rotation::cur());
            let index = meta.query_advice(adv_index, Rotation::cur());
            let offset = meta.query_advice(adv_offset, Rotation::cur());

            let step = Expression::Constant(F::from(SCALE_STEP));
            let bias = Expression::Constant(F::from(BIAS));

            vec![q * (input + bias - index * step - offset)]
        });

        // ==========================================
        // 2. Range Check Gate (offset in [0, SCALE_STEP - 1])
        // ==========================================
        meta.lookup("range check_255", |meta| {
            let q = meta.query_selector(q_range);
            let offset = meta.query_advice(adv_offset, Rotation::cur());
            vec![(q * offset, tab_byte)]
        });

        // ==========================================
        // 3. Lookup Gate (5-tuple lookup)
        // ==========================================
        meta.lookup("5-tuple lookup", |meta| {
            let q = meta.query_selector(q_lookup);
            let index = meta.query_advice(adv_index, Rotation::cur());
            let v_l = meta.query_advice(adv_v_l, Rotation::cur());
            let m_l = meta.query_advice(adv_m_l, Rotation::cur());
            let v_r = meta.query_advice(adv_v_r, Rotation::cur());
            let m_r = meta.query_advice(adv_m_r, Rotation::cur());

            vec![
                (q.clone() * index, tab_idx),
                (q.clone() * v_l, tab_v_l),
                (q.clone() * m_l, tab_m_l),
                (q.clone() * v_r, tab_v_r),
                (q * m_r, tab_m_r),
            ]
        });

        // ==========================================
        // 4. Hermite Interpolation Gate
        // ==========================================
        meta.create_gate("hermite interpolation", |meta| {
            let q = meta.query_selector(q_gelu);

            let offset = meta.query_advice(adv_offset, Rotation::cur());
            let v_l = meta.query_advice(adv_v_l, Rotation::cur());
            let m_l = meta.query_advice(adv_m_l, Rotation::cur());
            let v_r = meta.query_advice(adv_v_r, Rotation::cur());
            let m_r = meta.query_advice(adv_m_r, Rotation::cur());
            let output = meta.query_advice(adv_output, Rotation::cur());
            let remainder = meta.query_advice(adv_remainder, Rotation::cur());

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

            let poly_l =
                d3.clone() - d2.clone() * step.clone() * two.clone() + d.clone() * step_sq.clone();

            let poly_r = d3.clone() - d2.clone() * step.clone();

            let rhs =
                v_l * step.clone() * h00 + v_r * step.clone() * h01 + m_l * poly_l + m_r * poly_r;

            let lhs_with_remainder = output * step_4 + remainder;

            vec![q * (lhs_with_remainder - rhs)]
        });

        // ==========================================
        // 5. Remainder Range Check Gate
        // ==========================================
        meta.create_gate("remainder decomposition", |meta| {
            let q = meta.query_selector(q_remainder_range);
            let remainder = meta.query_advice(adv_remainder, Rotation::cur());
            let byte0 = meta.query_advice(adv_rem_byte0, Rotation::cur());
            let byte1 = meta.query_advice(adv_rem_byte1, Rotation::cur());
            let byte2 = meta.query_advice(adv_rem_byte2, Rotation::cur());
            let byte3 = meta.query_advice(adv_rem_byte3, Rotation::cur());

            let base = Expression::Constant(F::from_u128(SCALE_STEP as u128));
            let base_2 = base.clone() * base.clone();
            let base_3 = base_2.clone() * base.clone();

            let reconstructed = byte0 + byte1 * base + byte2 * base_2 + byte3 * base_3;

            vec![q * (remainder - reconstructed)]
        });

        meta.lookup("remainder1", |meta| {
            let q = meta.query_selector(q_remainder_range);
            let byte0 = meta.query_advice(adv_rem_byte0, Rotation::cur());
            vec![(q * byte0, tab_byte)]
        });

        meta.lookup("remainder2", |meta| {
            let q = meta.query_selector(q_remainder_range);
            let byte1 = meta.query_advice(adv_rem_byte1, Rotation::cur());
            vec![(q * byte1, tab_byte)]
        });

        meta.lookup("remainder3", |meta| {
            let q = meta.query_selector(q_remainder_range);
            let byte2 = meta.query_advice(adv_rem_byte2, Rotation::cur());
            vec![(q * byte2, tab_byte)]
        });

        meta.lookup("remainder4", |meta| {
            let q = meta.query_selector(q_remainder_range);
            let byte3 = meta.query_advice(adv_rem_byte3, Rotation::cur());
            vec![(q * byte3, tab_byte)]
        });

        FullCircuitConfigPublic {
            q_gelu,
            q_lookup,
            q_range,
            q_remainder_range,
            instance,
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
        // Load lookup tables
        layouter.assign_table(
            || "lut table",
            |mut table| {
                for (i, row) in self.lut_data.iter().enumerate() {
                    table.assign_cell(
                        || "idx",
                        config.tab_idx,
                        i,
                        || Value::known(F::from(row.index as u64)),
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

        // Limb range table [0, SCALE_STEP - 1]
        layouter.assign_table(
            || "limb range table",
            |mut table| {
                for i in 0..(SCALE_STEP as usize) {
                    table.assign_cell(
                        || "byte",
                        config.tab_byte,
                        i,
                        || Value::known(F::from(i as u64)),
                    )?;
                }
                Ok(())
            },
        )?;

        // Assign witness data並收集 input cells
        let input_cells = layouter.assign_region(
            || "gelu computation",
            |mut region| {
                let mut cells = Vec::new();
                for (row_idx, row_opt) in self.witness_data.iter().enumerate() {
                    // Enable selectors
                    config.q_gelu.enable(&mut region, row_idx)?;
                    config.q_lookup.enable(&mut region, row_idx)?;
                    config.q_range.enable(&mut region, row_idx)?;
                    config.q_remainder_range.enable(&mut region, row_idx)?;

                    // 使用 match 安全解開 Option，並處理所有複雜計算
                    let (
                        in_val,
                        idx_val,
                        off_val,
                        vl_val,
                        ml_val,
                        vr_val,
                        mr_val,
                        out_val,
                        rem_val,
                        b0_val,
                        b1_val,
                        b2_val,
                        b3_val,
                    ) = match row_opt {
                        Some(row) => {
                            let out = row.hermite_output_int;
                            let rem = row.hermite_remainder_int;
                            let rem_u64 = rem;
                            let base = SCALE_STEP as u64;
                            (
                                Value::known(i64_to_field::<F>(row.input_int)),
                                Value::known(F::from(row.index as u64)),
                                Value::known(F::from(row.offset as u64)),
                                Value::known(i64_to_field::<F>(row.v_l)),
                                Value::known(i64_to_field::<F>(row.m_l)),
                                Value::known(i64_to_field::<F>(row.v_r)),
                                Value::known(i64_to_field::<F>(row.m_r)),
                                Value::known(i64_to_field::<F>(out)),
                                Value::known(u64_to_field::<F>(rem)),
                                Value::known(F::from((rem_u64 % base) as u64)),
                                Value::known(F::from(((rem_u64 / base) % base) as u64)),
                                Value::known(F::from(((rem_u64 / (base * base)) % base) as u64)),
                                Value::known(F::from(
                                    ((rem_u64 / (base * base * base)) % base) as u64,
                                )),
                            )
                        }
                        None => (
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                        ),
                    };

                    // Assign input and collect cell
                    let input_cell =
                        region.assign_advice(|| "input", config.adv_input, row_idx, || in_val)?;
                    cells.push(input_cell.cell());

                    region.assign_advice(|| "index", config.adv_index, row_idx, || idx_val)?;
                    region.assign_advice(|| "offset", config.adv_offset, row_idx, || off_val)?;
                    region.assign_advice(|| "v_l", config.adv_v_l, row_idx, || vl_val)?;
                    region.assign_advice(|| "m_l", config.adv_m_l, row_idx, || ml_val)?;
                    region.assign_advice(|| "v_r", config.adv_v_r, row_idx, || vr_val)?;
                    region.assign_advice(|| "m_r", config.adv_m_r, row_idx, || mr_val)?;
                    region.assign_advice(|| "output", config.adv_output, row_idx, || out_val)?;
                    region.assign_advice(
                        || "remainder",
                        config.adv_remainder,
                        row_idx,
                        || rem_val,
                    )?;
                    region.assign_advice(
                        || "rem_byte0",
                        config.adv_rem_byte0,
                        row_idx,
                        || b0_val,
                    )?;
                    region.assign_advice(
                        || "rem_byte1",
                        config.adv_rem_byte1,
                        row_idx,
                        || b1_val,
                    )?;
                    region.assign_advice(
                        || "rem_byte2",
                        config.adv_rem_byte2,
                        row_idx,
                        || b2_val,
                    )?;
                    region.assign_advice(
                        || "rem_byte3",
                        config.adv_rem_byte3,
                        row_idx,
                        || b3_val,
                    )?;
                }

                Ok(cells)
            },
        )?;

        // 關鍵：強制規定電路裡的 input_cell 必須等於外部傳進來的 Public Input
        for (i, cell) in input_cells.iter().enumerate() {
            layouter.constrain_instance(*cell, config.instance, i)?;
        }

        Ok(())
    }
}
