// ==========================================
// Decomposition Only 電路：只驗證輸入分解
//
// 用途：
// - 獨立測試輸入分解的正確性
// - 驗證 input + BIAS = index × STEP + offset
// - 包含範圍檢查（offset ∈ [0, SCALE_STEP - 1]）
// - 不包含查表和插值計算
//
// 測試重點：
// - 輸入到索引和偏移量的分解
// - 偏移量的範圍約束
// - 數學等式的正確性
// ==========================================

use ff::PrimeField;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Expression, Selector, TableColumn},
    poly::Rotation,
};
use std::marker::PhantomData;

use crate::{i64_to_field, WitnessRow, BIAS, SCALE_STEP};

#[derive(Clone, Debug)]
pub struct DecompositionOnlyConfig {
    pub q_decomp: Selector,
    pub q_range: Selector,

    // Advice Columns
    pub adv_input: Column<Advice>,
    pub adv_index: Column<Advice>,
    pub adv_offset: Column<Advice>,

    // Range Check Table
    pub tab_byte: TableColumn,
}

pub struct DecompositionOnlyCircuit<F: PrimeField> {
    pub witness_data: Vec<Option<WitnessRow>>,
    pub _marker: PhantomData<F>,
}

impl<F: PrimeField> DecompositionOnlyCircuit<F> {
    pub fn new(witness_data: Vec<Option<WitnessRow>>) -> Self {
        Self {
            witness_data,
            _marker: PhantomData,
        }
    }
}

impl<F: PrimeField> Circuit<F> for DecompositionOnlyCircuit<F> {
    type Config = DecompositionOnlyConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            witness_data: vec![],
            _marker: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        let adv_input = meta.advice_column();
        let adv_index = meta.advice_column();
        let adv_offset = meta.advice_column();

        let tab_byte = meta.lookup_table_column();

        let q_decomp = meta.selector();
        let q_range = meta.complex_selector();

        // [約束 1] Range Check：offset ∈ [0, SCALE_STEP - 1]
        meta.lookup("Range Check", |meta| {
            let s = meta.query_selector(q_range);
            let offset = meta.query_advice(adv_offset, Rotation::cur());
            vec![(s * offset, tab_byte)]
        });

        // [約束 2] Input Decomposition：input + BIAS = index × STEP + offset
        meta.create_gate("Input Decomposition Only", |meta| {
            let s = meta.query_selector(q_decomp);

            let input = meta.query_advice(adv_input, Rotation::cur());
            let index = meta.query_advice(adv_index, Rotation::cur());
            let offset = meta.query_advice(adv_offset, Rotation::cur());

            let bias = Expression::Constant(F::from_u128(BIAS as u128));
            let step = Expression::Constant(F::from_u128(SCALE_STEP as u128));

            // 驗證：(input + bias) = (index × step + offset)
            let check = (input + bias) - (index * step + offset);

            vec![s * check]
        });

        DecompositionOnlyConfig {
            q_decomp,
            q_range,
            adv_input,
            adv_index,
            adv_offset,
            tab_byte,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<F>,
    ) -> Result<(), Error> {
        // 載入 Range Check Table (0..SCALE_STEP-1)
        layouter.assign_table(
            || "Load Range Check Table",
            |mut table| {
                for i in 0..(SCALE_STEP as usize) {
                    table.assign_cell(
                        || "byte",
                        config.tab_byte,
                        i,
                        || Value::known(F::from_u128(i as u128)),
                    )?;
                }
                Ok(())
            },
        )?;

        // 填入 Witness（只需要輸入分解相關的欄位）
        layouter.assign_region(
            || "Decomposition Test",
            |mut region| {
                for (i, row_opt) in self.witness_data.iter().enumerate() {
                    config.q_decomp.enable(&mut region, i)?;
                    config.q_range.enable(&mut region, i)?;

                    let (in_val, idx_val, off_val) = match row_opt {
                        Some(row) => (
                            Value::known(i64_to_field::<F>(row.input_int)),
                            Value::known(F::from_u128(row.index as u128)),
                            Value::known(F::from_u128(row.offset as u128)),
                        ),
                        None => (Value::unknown(), Value::unknown(), Value::unknown()),
                    };

                    region.assign_advice(|| "input", config.adv_input, i, || in_val)?;
                    region.assign_advice(|| "idx", config.adv_index, i, || idx_val)?;
                    region.assign_advice(|| "offset", config.adv_offset, i, || off_val)?;
                }
                Ok(())
            },
        )?;

        Ok(())
    }
}
