// ==========================================
// 完整電路：包含所有約束 (支援 KZG 正式環境與 Public Input)
// ==========================================

use ff::PrimeField;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{
        Advice,
        Circuit,
        Column,
        ConstraintSystem,
        Error,
        Expression,
        Instance, // ✨ 新增 Instance
        Selector,
        TableColumn,
    },
    poly::Rotation,
};
use std::marker::PhantomData;

use crate::{i64_to_field, u64_to_field, LutRow, WitnessRow, BIAS, SCALE_STEP};

#[derive(Clone, Debug)]
pub struct FullCircuitConfig {
    pub q_gelu: Selector,
    pub q_lookup: Selector,
    pub q_range: Selector,
    pub q_remainder_range: Selector,

    pub instance_input: Column<Instance>, // ✨ Public input: 輸入值
    pub instance_output: Column<Instance>, // ✨ Public input: 輸出值

    // Advice Columns
    pub adv_input: Column<Advice>, // 放 private input 的欄位
    pub adv_index: Column<Advice>,
    pub adv_offset: Column<Advice>,
    pub adv_output: Column<Advice>,
    pub adv_remainder: Column<Advice>,

    pub adv_v_l: Column<Advice>,
    pub adv_m_l: Column<Advice>,
    pub adv_v_r: Column<Advice>,
    pub adv_m_r: Column<Advice>,

    // Remainder bytes for range check
    pub adv_rem_byte0: Column<Advice>,
    pub adv_rem_byte1: Column<Advice>,
    pub adv_rem_byte2: Column<Advice>,
    pub adv_rem_byte3: Column<Advice>,

    // Table Columns
    pub tab_idx: TableColumn, // table column 是用來存放固定數據的，用於 lookup 查詢
    pub tab_v_l: TableColumn,
    pub tab_m_l: TableColumn,
    pub tab_v_r: TableColumn,
    pub tab_m_r: TableColumn,
    pub tab_byte: TableColumn, // 用於 range check 的 table (0..SCALE_STEP-1)
}

pub struct FullCircuit<F: PrimeField> {
    pub lut_data: Vec<LutRow>,
    pub witness_data: Vec<Option<WitnessRow>>, // ✨ 修正：加上 Option 支援空電路
    pub _marker: PhantomData<F>, // 用於告訴 Rust 這個結構體是泛型的(並且是有限域)，實際上不會存放 F 類型的數據
}

impl<F: PrimeField> FullCircuit<F> {
    // 初始化 full circuit 的建構子
    pub fn new(lut_data: Vec<LutRow>, witness_data: Vec<Option<WitnessRow>>) -> Self {
        Self {
            lut_data,
            witness_data,
            _marker: PhantomData,
        }
    }
}

impl<F: PrimeField> Circuit<F> for FullCircuit<F> {
    // 實作 Circuit trait，定義電路的結構和約束
    type Config = FullCircuitConfig; // 定義電路的配置類型，包含所有的 column 和 selector(靜態)
    type FloorPlanner = SimpleFloorPlanner; // 管理電路布局的工具(動態)，這裡使用簡單的 floor planner

    // 用來生成一個沒有私有數據( witness) 的電路，用來產生 VK 和 PK，這樣生成的 VK 和 PK 就不會依賴於特定的 witness 數據，可以重複使用
    fn without_witnesses(&self) -> Self {
        Self {
            lut_data: self.lut_data.clone(), // LUT 是固定的，空電路也需要
            witness_data: vec![None; self.witness_data.len()], // ✨ 修正：生成等長的空陣列
            _marker: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        let instance_input = meta.instance_column(); // ✨ Public Input: 輸入
        let instance_output = meta.instance_column(); // ✨ Public Input: 輸出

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

        let tab_idx = meta.lookup_table_column();
        let tab_v_l = meta.lookup_table_column();
        let tab_m_l = meta.lookup_table_column();
        let tab_v_r = meta.lookup_table_column();
        let tab_m_r = meta.lookup_table_column();
        let tab_byte = meta.lookup_table_column();

        let q_gelu = meta.selector(); // selector 是用來啟用特定約束的開關，當這個 selector 被啟用時，對應的約束才會生效
        let q_lookup = meta.complex_selector();
        let q_range = meta.complex_selector();
        let q_remainder_range = meta.complex_selector();

        // 確保 public input 和 witness 中的數值一致 (permutation argument、copy constraint)
        meta.enable_equality(instance_input); // ✨ 允許 input instance 參與數值傳遞
        meta.enable_equality(instance_output); // ✨ 允許 output instance 參與數值傳遞
        meta.enable_equality(adv_input);
        meta.enable_equality(adv_output);

        // [約束 1] Lookup 約束
        // 這裡定義了 lookup 約束，確保電路中的某些值必須存在於預先定義的表格中
        meta.lookup("look up", |meta| {
            let s = meta.query_selector(q_lookup); // 這個約束只有在 q_lookup selector 被啟用的行才會生效
            let idx = meta.query_advice(adv_index, Rotation::cur()); // 從 advice column 中讀取 index 的值， Rotation::cur() 表示當前行
            let v_l = meta.query_advice(adv_v_l, Rotation::cur());
            let m_l = meta.query_advice(adv_m_l, Rotation::cur());
            let v_r = meta.query_advice(adv_v_r, Rotation::cur());
            let m_r = meta.query_advice(adv_m_r, Rotation::cur());

            // 在開關 s 被啟用的情況下，advice column 中的 idx, v_l, m_l, v_r, m_r 的值必須和存在 lookup table 中的某一行完全匹配
            vec![
                (s.clone() * idx, tab_idx),
                (s.clone() * v_l, tab_v_l),
                (s.clone() * m_l, tab_m_l),
                (s.clone() * v_r, tab_v_r),
                (s.clone() * m_r, tab_m_r),
            ]
        });

        // [約束 2] Range Check 約束
        meta.lookup("Range Check", |meta| {
            let s = meta.query_selector(q_range);
            let offset = meta.query_advice(adv_offset, Rotation::cur());
            vec![(s * offset, tab_byte)]
        });

        // [約束 2.1-2.4] Remainder Range Check (每個 limb 必須在 [0, SCALE_STEP - 1])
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

        // [約束 2.5] Remainder 分解驗證（base = SCALE_STEP）
        meta.create_gate("Remainder Decomposition", |meta| {
            let s = meta.query_selector(q_remainder_range);
            let remainder = meta.query_advice(adv_remainder, Rotation::cur());
            let byte0 = meta.query_advice(adv_rem_byte0, Rotation::cur());
            let byte1 = meta.query_advice(adv_rem_byte1, Rotation::cur());
            let byte2 = meta.query_advice(adv_rem_byte2, Rotation::cur());
            let byte3 = meta.query_advice(adv_rem_byte3, Rotation::cur());

            let base = Expression::Constant(F::from_u128(SCALE_STEP as u128)); // limb 的基數是 SCALE_STEP
            let base_sq = base.clone() * base.clone();
            let base_3 = base_sq.clone() * base.clone();

            let recomposed = byte0 + byte1 * base.clone() + byte2 * base_sq + byte3 * base_3;
            vec![s * (remainder - recomposed)] // 當 s 被啟用時，驗證 remainder 是否正確分解為四個 byte 的組合
        });

        // [約束 3] Input Decomposition 約束
        meta.create_gate("Input Decomposition", |meta| {
            let s = meta.query_selector(q_gelu);
            let input = meta.query_advice(adv_input, Rotation::cur());
            let index = meta.query_advice(adv_index, Rotation::cur());
            let offset = meta.query_advice(adv_offset, Rotation::cur());

            let bias = Expression::Constant(F::from_u128(BIAS as u128));
            let step = Expression::Constant(F::from_u128(SCALE_STEP as u128));

            let check = (input + bias) - (index * step + offset);
            vec![s * check]
        });

        // [約束 4] Hermite Interpolation 約束
        meta.create_gate("Hermite Interpolation", |meta| {
            let s = meta.query_selector(q_gelu);

            let output = meta.query_advice(adv_output, Rotation::cur());
            let remainder = meta.query_advice(adv_remainder, Rotation::cur());
            let offset = meta.query_advice(adv_offset, Rotation::cur());
            let v_l = meta.query_advice(adv_v_l, Rotation::cur());
            let m_l = meta.query_advice(adv_m_l, Rotation::cur());
            let v_r = meta.query_advice(adv_v_r, Rotation::cur());
            let m_r = meta.query_advice(adv_m_r, Rotation::cur());

            let step = Expression::Constant(F::from_u128(SCALE_STEP as u128)); // 這裡的 step 是固定的常數，代表每個區間的寬度
            let two = Expression::Constant(F::from_u128(2));
            let three = Expression::Constant(F::from_u128(3));
            let step_sq = step.clone() * step.clone(); // step 的平方，代表區間寬度的二次方，會在 Hermite 插值的公式中出現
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

            vec![s * (lhs_with_remainder - rhs)]
        });

        // 返回配置
        FullCircuitConfig {
            q_gelu,
            q_lookup,
            q_range,
            q_remainder_range,
            instance_input,
            instance_output, // ✨ 兩個 public instance columns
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

    // 把數值填入前面 configure 定義的電路中 (填入 witness)
    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<F>,
    ) -> Result<(), Error> {
        // 載入 GELU Lookup Table
        layouter.assign_table(
            || "Load GELU Lookup Table",
            |mut table| {
                for (i, row) in self.lut_data.iter().enumerate() {
                    table.assign_cell(
                        || "idx",
                        config.tab_idx,
                        i,
                        || Value::known(F::from_u128(row.index as u128)),
                    )?; // Value::known 是用來告訴電路這個值是已知的(來自 witness)，而不是未知的變量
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

        // 載入 Range Check Table (0..SCALE_STEP-1)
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

        // 填入 Witness 資料，並收集所有 input 和 output cells
        let (input_cells, output_cells) = layouter.assign_region(
            || "Witness Logic",
            |mut region| {
                let mut input_cells = Vec::new();
                let mut output_cells = Vec::new();
                for (i, row_opt) in self.witness_data.iter().enumerate() {
                    // 啟用所有開關
                    config.q_gelu.enable(&mut region, i)?;
                    config.q_lookup.enable(&mut region, i)?;
                    config.q_range.enable(&mut region, i)?;
                    config.q_remainder_range.enable(&mut region, i)?;

                    // ✨ 使用 match 安全解開 Option，並處理所有複雜計算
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
                            let limb0 = rem_u64 % base;
                            let limb1 = (rem_u64 / base) % base;
                            let limb2 = (rem_u64 / (base * base)) % base;
                            let limb3 = (rem_u64 / (base * base * base)) % base;
                            (
                                Value::known(i64_to_field::<F>(row.input_int)),
                                Value::known(F::from_u128(row.index as u128)),
                                Value::known(F::from_u128(row.offset as u128)),
                                Value::known(i64_to_field::<F>(row.v_l)),
                                Value::known(i64_to_field::<F>(row.m_l)),
                                Value::known(i64_to_field::<F>(row.v_r)),
                                Value::known(i64_to_field::<F>(row.m_r)),
                                Value::known(i64_to_field::<F>(out)),
                                Value::known(u64_to_field::<F>(rem)),
                                Value::known(F::from_u128(limb0 as u128)),
                                Value::known(F::from_u128(limb1 as u128)),
                                Value::known(F::from_u128(limb2 as u128)),
                                Value::known(F::from_u128(limb3 as u128)),
                            )
                        }
                        // 空電路的情況下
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

                    // ✨ 填入 Advice 欄位，並抓取 input 和 output 的 Cell 參考
                    let input_cell =
                        region.assign_advice(|| "input", config.adv_input, i, || in_val)?;
                    input_cells.push(input_cell.cell());

                    region.assign_advice(|| "idx", config.adv_index, i, || idx_val)?;
                    region.assign_advice(|| "offset", config.adv_offset, i, || off_val)?;
                    region.assign_advice(|| "v_l", config.adv_v_l, i, || vl_val)?;
                    region.assign_advice(|| "m_l", config.adv_m_l, i, || ml_val)?;
                    region.assign_advice(|| "v_r", config.adv_v_r, i, || vr_val)?;
                    region.assign_advice(|| "m_r", config.adv_m_r, i, || mr_val)?;

                    let output_cell =
                        region.assign_advice(|| "output", config.adv_output, i, || out_val)?;
                    output_cells.push(output_cell.cell()); // ✨ 收集 output cell

                    region.assign_advice(|| "remainder", config.adv_remainder, i, || rem_val)?;

                    region.assign_advice(|| "rem_byte0", config.adv_rem_byte0, i, || b0_val)?;
                    region.assign_advice(|| "rem_byte1", config.adv_rem_byte1, i, || b1_val)?;
                    region.assign_advice(|| "rem_byte2", config.adv_rem_byte2, i, || b2_val)?;
                    region.assign_advice(|| "rem_byte3", config.adv_rem_byte3, i, || b3_val)?;
                }
                Ok((input_cells, output_cells))
            },
        )?;

        // ✨ 關鍵：強制規定電路裡的 input_cell 和 output_cell 必須等於外部傳進來的 Public Inputs
        for (i, cell) in input_cells.iter().enumerate() {
            layouter.constrain_instance(*cell, config.instance_input, i)?;
        }
        for (i, cell) in output_cells.iter().enumerate() {
            layouter.constrain_instance(*cell, config.instance_output, i)?;
        }

        Ok(())
    }
}
