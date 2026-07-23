// ==========================================
// Lookup Only 電路：只驗證查表正確性
//
// 用途：
// - 獨立測試 Lookup Table 是否正確載入
// - 驗證 witness 中的參數是否都能在 LUT 中找到
// - 不包含其他約束（輸入分解、Hermite 插值等）
//
// 測試重點：
// - LUT 資料完整性
// - Witness 與 LUT 的對應關係
// - Lookup argument 的正確性
// ==========================================

use ff::PrimeField;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Selector, TableColumn},
    poly::Rotation,
};
use std::marker::PhantomData;

use crate::{i64_to_field, LutRow, WitnessRow};

#[derive(Clone, Debug)]
pub struct LookupOnlyConfig {
    pub q_lookup: Selector,

    // Advice Columns（只需要查表相關的）
    pub adv_index: Column<Advice>,
    pub adv_v_l: Column<Advice>,
    pub adv_m_l: Column<Advice>,
    pub adv_v_r: Column<Advice>,
    pub adv_m_r: Column<Advice>,

    // Table Columns
    pub tab_idx: TableColumn,
    pub tab_v_l: TableColumn,
    pub tab_m_l: TableColumn,
    pub tab_v_r: TableColumn,
    pub tab_m_r: TableColumn,
}

pub struct LookupOnlyCircuit<F: PrimeField> {
    pub lut_data: Vec<LutRow>,
    pub witness_data: Vec<Option<WitnessRow>>,
    pub _marker: PhantomData<F>,
}

impl<F: PrimeField> LookupOnlyCircuit<F> {
    pub fn new(lut_data: Vec<LutRow>, witness_data: Vec<Option<WitnessRow>>) -> Self {
        Self {
            lut_data,
            witness_data,
            _marker: PhantomData,
        }
    }
}

impl<F: PrimeField> Circuit<F> for LookupOnlyCircuit<F> {
    type Config = LookupOnlyConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            lut_data: vec![],
            witness_data: vec![],
            _marker: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        let adv_index = meta.advice_column();
        let adv_v_l = meta.advice_column();
        let adv_m_l = meta.advice_column();
        let adv_v_r = meta.advice_column();
        let adv_m_r = meta.advice_column();

        let tab_idx = meta.lookup_table_column();
        let tab_v_l = meta.lookup_table_column();
        let tab_m_l = meta.lookup_table_column();
        let tab_v_r = meta.lookup_table_column();
        let tab_m_r = meta.lookup_table_column();

        let q_lookup = meta.complex_selector();

        // 只有 Lookup 約束
        meta.lookup("look up", |meta| {
            let s = meta.query_selector(q_lookup);
            let idx = meta.query_advice(adv_index, Rotation::cur());
            let v_l = meta.query_advice(adv_v_l, Rotation::cur());
            let m_l = meta.query_advice(adv_m_l, Rotation::cur());
            let v_r = meta.query_advice(adv_v_r, Rotation::cur());
            let m_r = meta.query_advice(adv_m_r, Rotation::cur());

            vec![
                (s.clone() * idx, tab_idx),
                (s.clone() * v_l, tab_v_l),
                (s.clone() * m_l, tab_m_l),
                (s.clone() * v_r, tab_v_r),
                (s.clone() * m_r, tab_m_r),
            ]
        });

        LookupOnlyConfig {
            q_lookup,
            adv_index,
            adv_v_l,
            adv_m_l,
            adv_v_r,
            adv_m_r,
            tab_idx,
            tab_v_l,
            tab_m_l,
            tab_v_r,
            tab_m_r,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<F>,
    ) -> Result<(), Error> {
        // 載入 Lookup Table
        layouter.assign_table(
            || "Load Lookup Table",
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

        // 填入 Witness（只需要查表相關的欄位）
        layouter.assign_region(
            || "Lookup Test",
            |mut region| {
                for (i, row_opt) in self.witness_data.iter().enumerate() {
                    config.q_lookup.enable(&mut region, i)?;

                    // ✨ 核心修正：使用 match 安全地處理 Option
                    let (idx_val, v_l_val, m_l_val, v_r_val, m_r_val) = match row_opt {
                        Some(r) => (
                            Value::known(F::from_u128(r.index as u128)),
                            Value::known(i64_to_field::<F>(r.v_l)),
                            Value::known(i64_to_field::<F>(r.m_l)),
                            Value::known(i64_to_field::<F>(r.v_r)),
                            Value::known(i64_to_field::<F>(r.m_r)),
                        ),
                        None => (
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                            Value::unknown(),
                        ),
                    };

                    region.assign_advice(|| "idx", config.adv_index, i, || idx_val)?;
                    region.assign_advice(|| "v_l", config.adv_v_l, i, || v_l_val)?;
                    region.assign_advice(|| "m_l", config.adv_m_l, i, || m_l_val)?;
                    region.assign_advice(|| "v_r", config.adv_v_r, i, || v_r_val)?;
                    region.assign_advice(|| "m_r", config.adv_m_r, i, || m_r_val)?;
                }
                Ok(())
            },
        )?;

        Ok(())
    }
}
