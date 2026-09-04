// ==========================================
// ZK-GELU 主程式
// 提供統一入口來運行不同的電路測試和生產環境功能
// ==========================================

use halo2_proofs::dev::MockProver;
use halo2curves::bn256::Fr;

// 引入模組化的元件
use zk_gelu::circuits::{
    DecompositionOnlyCircuit,
    FullCircuit,
    FullCircuitPublic, // 新增：用於測試
    HermiteOnlyCircuit,
    LookupOnlyCircuit,
};
use zk_gelu::{load_lut, load_witness};

fn main() {
    use std::env;

    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("help");

    // 讀取數據
    let lut = load_lut("new_gelu_lut_0.25.json").expect("無法載入 LUT");
    let witness = load_witness("new_witness_layer_0_new.json").expect("無法載入 witness");

    // 將 Vec<WitnessRow> 轉換為 Vec<Option<WitnessRow>>
    let witness_opt: Vec<Option<_>> = witness.into_iter().map(Some).collect();

    let k = 18; // 電路大小 (2^18 = 262,144 rows)

    println!("========================================");
    println!("ZK-GELU 模組化電路測試系統");
    println!("========================================");
    println!("LUT 行數: {}", lut.len());
    println!("Witness 行數: {}", witness_opt.len());
    println!("電路規模: k={} (2^{} = {} rows)", k, k, 1 << k);
    println!("========================================\n");

    match mode {
        "full" => {
            println!("🔷 [完整電路] 驗證所有約束\n");
            println!("包含約束：");
            println!("  ✓ Lookup 約束（查表驗證）");
            println!("  ✓ Range Check 約束（範圍檢查）");
            println!("  ✓ Input Decomposition 約束（輸入分解）");
            println!("  ✓ Hermite Interpolation 約束（插值計算）");
            println!("  ✓ Remainder Range Check 約束（餘數範圍檢查 - 防止 prover 作弊）\n");

            let circuit = FullCircuit::<Fr>::new(lut, witness_opt);
            let prover = MockProver::run(k, &circuit, vec![]).expect("MockProver 建立失敗");

            match prover.verify() {
                Ok(_) => {
                    println!("✅ 完整電路驗證成功！");
                    println!(
                        "   所有 {} 個 witness 均通過所有約束。",
                        circuit.witness_data.len()
                    );
                }
                Err(e) => {
                    println!("❌ 完整電路驗證失敗！");
                    println!("{:#?}", e);
                }
            }
        }

        "lookup" => {
            println!("🔷 [Lookup Only] 只驗證查表約束\n");
            println!("測試目的：");
            println!("  - 驗證 LUT 資料正確載入");
            println!("  - 驗證 witness 參數能在 LUT 中找到");
            println!("  - 不包含其他約束\n");

            let circuit = LookupOnlyCircuit::<Fr>::new(lut, witness_opt);
            let prover = MockProver::run(k, &circuit, vec![]).expect("MockProver 建立失敗");

            match prover.verify() {
                Ok(_) => {
                    println!("✅ Lookup 約束驗證成功！");
                    println!("   所有 witness 的 (index, v_l, m_l, v_r, m_r) 都在 LUT 中。");
                }
                Err(e) => {
                    println!("❌ Lookup 約束驗證失敗！");
                    println!("{:#?}", e);
                }
            }
        }

        "hermite" => {
            println!("🔷 [Hermite Only] 只驗證 Hermite 插值計算\n");
            println!("測試目的：");
            println!("  - 驗證 Hermite 三次插值公式");
            println!("  - 驗證 output × S⁴ + remainder = RHS");
            println!("  - 驗證 remainder < S⁴（防止 prover 作弊）");
            println!("  - 不包含查表和輸入分解\n");

            let circuit = HermiteOnlyCircuit::<Fr>::new(witness_opt);
            let prover = MockProver::run(k, &circuit, vec![]).expect("MockProver 建立失敗");

            match prover.verify() {
                Ok(_) => {
                    println!("✅ Hermite 插值約束驗證成功！");
                    println!("   插值計算公式正確無誤。");
                }
                Err(e) => {
                    println!("❌ Hermite 插值約束驗證失敗！");
                    println!("{:#?}", e);
                }
            }
        }

        "decompose" => {
            println!("🔷 [Decomposition Only] 只驗證輸入分解\n");
            println!("測試目的：");
            println!("  - 驗證 input + BIAS = index × STEP + offset");
            println!("  - 驗證 offset ∈ [0, SCALE_STEP - 1]");
            println!("  - 不包含查表和插值計算\n");

            let circuit = DecompositionOnlyCircuit::<Fr>::new(witness_opt);
            let prover = MockProver::run(k, &circuit, vec![]).expect("MockProver 建立失敗");

            match prover.verify() {
                Ok(_) => {
                    println!("✅ 輸入分解約束驗證成功！");
                    println!("   所有輸入都正確分解為 index 和 offset。");
                }
                Err(e) => {
                    println!("❌ 輸入分解約束驗證失敗！");
                    println!("{:#?}", e);
                }
            }
        }

        "all" => {
            println!("🔷 [全面測試] 依序測試所有電路\n");

            println!("1️⃣  測試完整電路...");
            let circuit_full = FullCircuit::<Fr>::new(lut.clone(), witness_opt.clone());
            match MockProver::run(k, &circuit_full, vec![]).unwrap().verify() {
                Ok(_) => println!("   ✅ 完整電路通過"),
                Err(_) => println!("   ❌ 完整電路失敗"),
            }

            println!("\n2️⃣  測試 Lookup 約束...");
            let circuit_lookup = LookupOnlyCircuit::<Fr>::new(lut.clone(), witness_opt.clone());
            match MockProver::run(k, &circuit_lookup, vec![])
                .unwrap()
                .verify()
            {
                Ok(_) => println!("   ✅ Lookup 約束通過"),
                Err(_) => println!("   ❌ Lookup 約束失敗"),
            }

            println!("\n3️⃣  測試 Hermite 插值...");
            let circuit_hermite = HermiteOnlyCircuit::<Fr>::new(witness_opt.clone());
            match MockProver::run(k, &circuit_hermite, vec![])
                .unwrap()
                .verify()
            {
                Ok(_) => println!("   ✅ Hermite 插值通過"),
                Err(_) => println!("   ❌ Hermite 插值失敗"),
            }

            println!("\n4️⃣  測試輸入分解...");
            let circuit_decomp = DecompositionOnlyCircuit::<Fr>::new(witness_opt.clone());
            match MockProver::run(k, &circuit_decomp, vec![])
                .unwrap()
                .verify()
            {
                Ok(_) => println!("   ✅ 輸入分解通過"),
                Err(_) => println!("   ❌ 輸入分解失敗"),
            }

            println!("\n========================================");
            println!("全面測試完成！");
            println!("========================================");
        }

        "test_public_mock" => {
            println!("🔷 [MockProver 測試] 測試 FullCircuitPublic\n");
            println!("使用 MockProver 驗證帶 public instance 的電路\n");

            let circuit = FullCircuitPublic::<Fr>::new(lut, witness_opt.clone());

            // 構建 public instances
            let mut instances = Vec::new();
            for w_opt in &witness_opt {
                if let Some(w) = w_opt {
                    let input_field = zk_gelu::i64_to_field::<Fr>(w.input_int);
                    instances.push(input_field);
                }
            }

            println!("Public instances: {}", instances.len());

            let prover =
                MockProver::run(k, &circuit, vec![instances]).expect("MockProver 建立失敗");

            match prover.verify() {
                Ok(_) => {
                    println!("✅ MockProver 驗證成功！");
                    println!("   電路約束正確，包括 public instance 約束。");
                }
                Err(e) => {
                    println!("❌ MockProver 驗證失敗！");
                    println!("{:#?}", e);
                }
            }
        }

        _ => {
            println!("📖 使用說明\n");
            println!("🧪 開發測試命令（使用 MockProver）：");
            println!("  cargo run -- full        完整電路（所有約束）");
            println!("  cargo run -- lookup      只測試 Lookup 約束");
            println!("  cargo run -- hermite     只測試 Hermite 插值");
            println!("  cargo run -- decompose   只測試輸入分解");
            println!("  cargo run -- all         依序測試所有電路\n");

            println!("🚀 生產環境命令（真實零知識證明）：");
            println!("  cargo run -- production         執行完整 Setup→Prove→Verify 流程（⚠️ 有安全問題）");
            println!("  cargo run -- production_public  執行修復版流程（✅ 有 public instance）\n");

            println!("💡 建議工作流程：");
            println!("  📋 開發階段：");
            println!("     1. 先用 'all' 快速檢查所有模組");
            println!("     2. 如果有失敗，用單獨的命令定位問題");
            println!("     3. 修復後用 'full' 進行完整驗證\n");
            println!("  🚀 部署階段：");
            println!("     1. production_public → 完整測試真實 proof 生成和驗證（✅ 推薦）");
            println!("     2. production → 測試無 public instance 的版本（僅用於理解問題）\n");

            println!("🔍 模組說明：");
            println!("  - full:              驗證整個 GELU 電路的正確性");
            println!("  - lookup:            驗證 LUT 資料和查表機制");
            println!("  - hermite:           驗證三次插值計算公式");
            println!("  - decompose:         驗證輸入分解邏輯");
            println!(
                "  - production:        無 public instance（⚠️ 安全問題：任何 witness 都會驗證）"
            );
            println!("  - production_public: 有 public instance（✅ 正確：只有對應輸入的 witness 才會驗證）\n");

            println!("⚠️  注意事項：");
            println!("  - 'production*' 命令會生成真實的零知識證明");
            println!("  - Setup 階段需要 2-5 分鐘");
            println!("  - Prove 階段需要 30-120 秒");
            println!("  - Verify 階段只需要 < 1 秒");
            println!("  - 證明會保存到 ./proofs/proof.bin");
            println!("");
            println!("❓ Public Instance 的重要性：");
            println!("  • 沒有 public instance：Verifier 只知道「存在某個滿足約束的計算」");
            println!("     → 任何正確格式的 witness 都會驗證成功（即使計算錯誤）");
            println!("  • 有 public instance：Verifier 知道「對於特定的輸入，計算結果正確」");
            println!("     → 只有對應輸入的正確 witness 才會驗證成功");
        }
    }
}
