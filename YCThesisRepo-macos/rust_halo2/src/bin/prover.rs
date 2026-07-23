use halo2_proofs::{
    halo2curves::bn256::{Bn256, G1Affine},
    plonk::{create_proof, keygen_pk, keygen_vk, verify_proof},
    poly::kzg::{
        commitment::{KZGCommitmentScheme, ParamsKZG},
        multiopen::{ProverSHPLONK, VerifierSHPLONK},
        strategy::SingleStrategy,
    },
    transcript::{
        Blake2bRead, Blake2bWrite, Challenge255, TranscriptReadBuffer, TranscriptWriterBuffer,
    },
};
use rand::rngs::OsRng;
use std::time::Instant;

// 修正 1：使用 zk_gelu 來引入你 lib 裡的結構，而不是 crate::
use zk_gelu::circuits::lookup_only::LookupOnlyCircuit;
use zk_gelu::{LutRow, WitnessRow};

// 修正 2：加入 main 函數作為程式進入點
fn main() {
    println!("=== 準備測試資料 ===");
    // 先塞一點假資料來測試 KZG 流程，跑通後你再把它換成讀取 JSON 的邏輯
    let lut_data = vec![
        LutRow {
            index: 0,
            fixed_val_l: 0,
            fixed_slope_l: 0,
            fixed_val_r: 0,
            fixed_slope_r: 0,
        },
        LutRow {
            index: 1,
            fixed_val_l: 1,
            fixed_slope_l: 1,
            fixed_val_r: 1,
            fixed_slope_r: 1,
        },
    ];

    let witness_data = vec![
        WitnessRow {
            index: 0,
            v_l: 0,
            m_l: 0,
            v_r: 0,
            m_r: 0,
            input_int: 0,
            offset: 0,
            hermite_output_int: 0,
            hermite_remainder_int: 0,
        },
        WitnessRow {
            index: 1,
            v_l: 1,
            m_l: 1,
            v_r: 1,
            m_r: 1,
            input_int: 1,
            offset: 1,
            hermite_output_int: 1,
            hermite_remainder_int: 0,
        },
    ];

    println!("資料準備完畢，開始執行正式生產環境 Prover！");
    run_production_prover(lut_data, witness_data);
}

pub fn run_production_prover(lut_data: Vec<LutRow>, witness_data: Vec<WitnessRow>) {
    let k = 10;
    println!("\n1. 正在生成 KZG 參數 (k={})...", k);
    let start = Instant::now();
    let params: ParamsKZG<Bn256> = ParamsKZG::setup(k, OsRng);
    println!("   完成！耗時: {:?}", start.elapsed());

    let witness_opt: Vec<Option<WitnessRow>> = witness_data.into_iter().map(Some).collect();
    let circuit = LookupOnlyCircuit::new(lut_data, witness_opt);

    println!("2. 正在生成 VK 與 PK...");
    let start = Instant::now();
    let vk = keygen_vk(&params, &circuit).expect("VK 生成失敗");
    let pk = keygen_pk(&params, vk, &circuit).expect("PK 生成失敗");
    println!("   完成！耗時: {:?}", start.elapsed());

    println!("3. 正在生成零知識證明 (Proof)...");
    let start = Instant::now();

    // 修正 3：為 Challenge255 加上 <G1Affine> 泛型參數
    let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(vec![]);

    create_proof::<
        KZGCommitmentScheme<Bn256>,
        ProverSHPLONK<'_, Bn256>,
        Challenge255<G1Affine>,
        _,
        Blake2bWrite<Vec<u8>, G1Affine, Challenge255<G1Affine>>,
        _,
    >(
        &params,
        &pk,
        &[circuit],
        &[&[]], // Public Input (Instance) 目前為空
        OsRng,
        &mut transcript,
    )
    .expect("Proof 生成失敗");

    let proof: Vec<u8> = transcript.finalize();
    println!(
        "   Proof 生成成功！大小: {} bytes, 耗時: {:?}",
        proof.len(),
        start.elapsed()
    );

    println!("4. Verifier 正在驗證證明...");
    let start = Instant::now();
    let strategy = SingleStrategy::new(&params);
    let mut transcript_read = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof[..]);

    let verify_result = verify_proof::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<'_, Bn256>,
        Challenge255<G1Affine>,
        Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
        SingleStrategy<'_, Bn256>,
    >(
        &params,
        pk.get_vk(),
        strategy,
        &[&[]], // Verifier 的 Public Input 也要是空的
        &mut transcript_read,
    );

    assert!(verify_result.is_ok(), "❌ 證明驗證失敗！");
    println!("   ✅ 證明驗證成功！耗時: {:?}", start.elapsed());
}
