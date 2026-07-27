// ==========================================
// Hermite Only 電路：只驗證 Hermite 插值計算
//
// 用途：
// - 獨立測試 Hermite 三次插值公式的正確性
// - 驗證 output × S⁴ + remainder = RHS
// - 驗證 remainder < S⁴ (防止 prover 作弊)
// - 不包含查表和輸入分解約束
//
// 測試重點：
// - Hermite 插值數學公式
// - 帶餘數的整數除法證明
// - 餘數範圍約束 (安全性關鍵)
// - 插值計算的精確度
// ==========================================

use ff::PrimeField;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Expression, Selector, TableColumn},
    poly::Rotation,
};
use std::marker::PhantomData;

use crate::{i64_to_field, u64_to_field, WitnessRow, SCALE_STEP};

#[derive(Clone, Debug)]
pub struct HermiteOnlyConfig {
    pub q_hermite: Selector,
    pub q_remainder_range: Selector,

    // Advice Columns（Hermite 插值所需的參數）
    pub adv_offset: Column<Advice>,
    pub adv_v_l: Column<Advice>,
    pub adv_m_l: Column<Advice>,
    pub adv_v_r: Column<Advice>,
    pub adv_m_r: Column<Advice>,
    pub adv_output: Column<Advice>,
    pub adv_remainder: Column<Advice>,

    // Remainder 分解為 4 個 base-SCALE_STEP limbs (用於範圍檢查)
    pub adv_rem_byte0: Column<Advice>,
    pub adv_rem_byte1: Column<Advice>,
    pub adv_rem_byte2: Column<Advice>,
    pub adv_rem_byte3: Column<Advice>,

    // Range Check Table
    pub tab_byte: TableColumn,
}

pub struct HermiteOnlyCircuit<F: PrimeField> {
    pub witness_data: Vec<Option<WitnessRow>>,
    pub _marker: PhantomData<F>,
}

impl<F: PrimeField> HermiteOnlyCircuit<F> {
    pub fn new(witness_data: Vec<Option<WitnessRow>>) -> Self {
        Self {
            witness_data,
            _marker: PhantomData,
        }
    }
}

impl<F: PrimeField> Circuit<F> for HermiteOnlyCircuit<F> {
    type Config = HermiteOnlyConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            witness_data: vec![],
            _marker: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        let adv_offset = meta.advice_column();
        let adv_v_l = meta.advice_column();
        let adv_m_l = meta.advice_column();
        let adv_v_r = meta.advice_column();
        let adv_m_r = meta.advice_column();
        let adv_output = meta.advice_column();
        let adv_remainder = meta.advice_column();

        // Remainder bytes for range check
        let adv_rem_byte0 = meta.advice_column();
        let adv_rem_byte1 = meta.advice_column();
        let adv_rem_byte2 = meta.advice_column();
        let adv_rem_byte3 = meta.advice_column();

        let tab_byte = meta.lookup_table_column();

        let q_hermite = meta.selector();
        let q_remainder_range = meta.complex_selector();

        // [約束 1] Remainder 範圍檢查 (每個 limb 必須在 [0, SCALE_STEP - 1])
        meta.lookup("Remainder1", |meta| {
            let s = meta.query_selector(q_remainder_range);
            let byte0 = meta.query_advice(adv_rem_byte0, Rotation::cur());
            vec![(s * byte0, tab_byte)]
        });

        meta.lookup("Remainder2", |meta| {
            let s = meta.query_selector(q_remainder_range);
            let byte1 = meta.query_advice(adv_rem_byte1, Rotation::cur());
            vec![(s * byte1, tab_byte)]
        });

        meta.lookup("Remainder3", |meta| {
            let s = meta.query_selector(q_remainder_range);
            let byte2 = meta.query_advice(adv_rem_byte2, Rotation::cur());
            vec![(s * byte2, tab_byte)]
        });

        meta.lookup("Remainder4", |meta| {
            let s = meta.query_selector(q_remainder_range);
            let byte3 = meta.query_advice(adv_rem_byte3, Rotation::cur());
            vec![(s * byte3, tab_byte)]
        });

        // [約束 2] Remainder 分解驗證
        // 確保 remainder = limb0 + limb1*SCALE_STEP + limb2*SCALE_STEP² + limb3*SCALE_STEP³
        meta.create_gate("Remainder Decomposition", |meta| {
            let s = meta.query_selector(q_remainder_range);

            let remainder = meta.query_advice(adv_remainder, Rotation::cur());
            let byte0 = meta.query_advice(adv_rem_byte0, Rotation::cur());
            let byte1 = meta.query_advice(adv_rem_byte1, Rotation::cur());
            let byte2 = meta.query_advice(adv_rem_byte2, Rotation::cur());
            let byte3 = meta.query_advice(adv_rem_byte3, Rotation::cur());

            let base = Expression::Constant(F::from_u128(SCALE_STEP as u128));
            let base_sq = base.clone() * base.clone();
            let base_3 = base_sq.clone() * base.clone();

            let recomposed = byte0 + byte1 * base.clone() + byte2 * base_sq + byte3 * base_3;

            vec![s * (remainder - recomposed)]
        });

        // [約束 3] Hermite Interpolation
        meta.create_gate("Hermite Interpolation Only", |meta| {
            let s = meta.query_selector(q_hermite);

            let output = meta.query_advice(adv_output, Rotation::cur());
            let remainder = meta.query_advice(adv_remainder, Rotation::cur());
            let offset = meta.query_advice(adv_offset, Rotation::cur());
            let v_l = meta.query_advice(adv_v_l, Rotation::cur());
            let m_l = meta.query_advice(adv_m_l, Rotation::cur());
            let v_r = meta.query_advice(adv_v_r, Rotation::cur());
            let m_r = meta.query_advice(adv_m_r, Rotation::cur());

            // Constants
            let step = Expression::Constant(F::from_u128(SCALE_STEP as u128));
            let two = Expression::Constant(F::from_u128(2));
            let three = Expression::Constant(F::from_u128(3));
            let step_sq = step.clone() * step.clone();
            let step_3 = step_sq.clone() * step.clone();
            let step_4 = step_3.clone() * step.clone();

            // Delta powers
            let d = offset;
            let d2 = d.clone() * d.clone(); // d²
            let d3 = d2.clone() * d.clone(); // d³

            // Basis Polynomials
            let h00 = d3.clone() * two.clone()                    // h00 = 2d³ - 3d²S + S³
                    - d2.clone() * step.clone() * three.clone()
                + step_3.clone();

            let h01 = d2.clone() * step.clone() * three.clone()   // h01 = -2d³ + 3d²S
                    - d3.clone() * two.clone();

            let poly_l = d3.clone()
                       - d2.clone() * step.clone() * two.clone()  // h10 = d³ - 2d²S + dS²
                       + d.clone() * step_sq.clone();

            let poly_r = d3.clone() - d2.clone() * step.clone(); // h11 = d³ - d²S

            // Hermite formula RHS
            let rhs = v_l * step.clone() * h00                    // RHS = v_l * S * h00 + v_r * S * h01 + m_l * h10 + m_r * h11
                    + v_r * step.clone() * h01
                    + m_l * poly_l
                    + m_r * poly_r;

            // 驗證：output × S⁴ + remainder = RHS
            let lhs_with_remainder = output * step_4 + remainder;

            vec![s * (lhs_with_remainder - rhs)]
        });

        HermiteOnlyConfig {
            q_hermite,
            q_remainder_range,
            adv_offset,
            adv_v_l,
            adv_m_l,
            adv_v_r,
            adv_m_r,
            adv_output,
            adv_remainder,
            adv_rem_byte0,
            adv_rem_byte1,
            adv_rem_byte2,
            adv_rem_byte3,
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
            || "Load Limb Range Check Table",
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

        layouter.assign_region(
            || "Hermite Interpolation Test",
            |mut region| {
                for (i, row_opt) in self.witness_data.iter().enumerate() {
                    config.q_hermite.enable(&mut region, i)?;
                    config.q_remainder_range.enable(&mut region, i)?;

                    let (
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
                            let output_val = row.hermite_output_int;
                            let remainder_val = row.hermite_remainder_int;
                            let rem = remainder_val;
                            let base = SCALE_STEP as u64;
                            (
                                Value::known(F::from_u128(row.offset as u128)),
                                Value::known(i64_to_field::<F>(row.v_l)),
                                Value::known(i64_to_field::<F>(row.m_l)),
                                Value::known(i64_to_field::<F>(row.v_r)),
                                Value::known(i64_to_field::<F>(row.m_r)),
                                Value::known(i64_to_field::<F>(output_val)),
                                Value::known(u64_to_field::<F>(remainder_val)),
                                Value::known(F::from_u128((rem % base) as u128)),
                                Value::known(F::from_u128(((rem / base) % base) as u128)),
                                Value::known(F::from_u128(((rem / (base * base)) % base) as u128)),
                                Value::known(F::from_u128(
                                    ((rem / (base * base * base)) % base) as u128,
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
                        ),
                    };

                    region.assign_advice(|| "offset", config.adv_offset, i, || off_val)?;
                    region.assign_advice(|| "v_l", config.adv_v_l, i, || vl_val)?;
                    region.assign_advice(|| "m_l", config.adv_m_l, i, || ml_val)?;
                    region.assign_advice(|| "v_r", config.adv_v_r, i, || vr_val)?;
                    region.assign_advice(|| "m_r", config.adv_m_r, i, || mr_val)?;
                    region.assign_advice(|| "output", config.adv_output, i, || out_val)?;
                    region.assign_advice(|| "remainder", config.adv_remainder, i, || rem_val)?;
                    region.assign_advice(|| "rem_byte0", config.adv_rem_byte0, i, || b0_val)?;
                    region.assign_advice(|| "rem_byte1", config.adv_rem_byte1, i, || b1_val)?;
                    region.assign_advice(|| "rem_byte2", config.adv_rem_byte2, i, || b2_val)?;
                    region.assign_advice(|| "rem_byte3", config.adv_rem_byte3, i, || b3_val)?;
                }
                Ok(())
            },
        )?;

        Ok(())
    }
}
