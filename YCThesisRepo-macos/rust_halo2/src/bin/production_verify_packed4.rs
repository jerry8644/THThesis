use halo2_proofs::{
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{verify_proof, VerifyingKey},
    poly::{
        commitment::Params,
        kzg::{
            commitment::{KZGCommitmentScheme, ParamsKZG},
            multiopen::VerifierSHPLONK,
            strategy::SingleStrategy,
        },
    },
    transcript::{Blake2bRead, Challenge255, TranscriptReadBuffer},
    SerdeFormat,
};
use std::{
    env,
    fs::{read, File},
    path::Path,
    time::Instant,
};

use zk_gelu::circuits::FullCircuitPacked4;
use zk_gelu::{
    load_config, load_public_instances, save_json, save_text, sha256_file, VerifyMetadata,
    DEFAULT_CONFIG_PATH, DEFAULT_OUTPUT_DIR,
};

const PACKED_SLOTS: usize = 4;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let config_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or(DEFAULT_CONFIG_PATH);
    let output_dir = args
        .get(2)
        .map(String::as_str)
        .unwrap_or(DEFAULT_OUTPUT_DIR);

    println!("========================================");
    println!("ZK activation/Hermite packed4 production verifier");
    println!("========================================\n");

    println!("1. Loading config and proof artifacts...");
    let config = load_config(config_path)?;
    let activation = config.activation_id()?.to_string();
    let public_path = Path::new(output_dir).join("public_instances.json");
    let params_path = Path::new(output_dir).join("params.bin");
    let vk_path = Path::new(output_dir).join("vk.bin");
    let proof_path = Path::new(output_dir).join("proof.bin");

    let public = load_public_instances(&public_path.to_string_lossy())?;
    let packed_instances = public.to_packed_field_instances::<Fr>(PACKED_SLOTS);
    let packed_instance_refs: Vec<&[Fr]> = packed_instances.iter().map(Vec::as_slice).collect();

    let mut params_file = File::open(&params_path)?;
    let params = ParamsKZG::<Bn256>::read_custom(&mut params_file, SerdeFormat::Processed)?;
    let mut vk_file = File::open(&vk_path)?;
    let vk = VerifyingKey::<G1Affine>::read::<_, FullCircuitPacked4<Fr>>(
        &mut vk_file,
        SerdeFormat::Processed,
    )?;
    let proof = read(&proof_path)?;

    println!("   Config: {}", config_path);
    println!("   Activation: {}", activation);
    println!("   Params: {}", params_path.display());
    println!("   VK: {}", vk_path.display());
    println!("   Proof: {} ({} bytes)", proof_path.display(), proof.len());
    println!(
        "   Public instances: {} input + {} output, packed into {} columns\n",
        public.input.len(),
        public.output.len(),
        PACKED_SLOTS * 2
    );

    println!("2. Verifying proof...");
    let start = Instant::now();
    let strategy = SingleStrategy::new(&params);
    let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof[..]);
    verify_proof::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<'_, Bn256>,
        Challenge255<G1Affine>,
        Blake2bRead<&[u8], G1Affine, Challenge255<G1Affine>>,
        SingleStrategy<'_, Bn256>,
    >(
        &params,
        &vk,
        strategy,
        &[packed_instance_refs.as_slice()],
        &mut transcript,
    )?;

    println!("   Verification succeeded");
    let verify_time = start.elapsed();
    println!("   Time: {:?}", verify_time);

    let metadata = VerifyMetadata {
        config_path: config_path.to_string(),
        output_dir: output_dir.to_string(),
        activation,
        layout: "packed4".to_string(),
        packed_slots: PACKED_SLOTS,
        k: params.k(),
        public_input_count: public.input.len(),
        public_output_count: public.output.len(),
        proof_size_bytes: proof.len(),
        verify_time_ms: verify_time.as_millis(),
        verification_succeeded: true,
        config_sha256: sha256_file(Path::new(config_path))?,
        params_sha256: sha256_file(&params_path)?,
        vk_sha256: sha256_file(&vk_path)?,
        proof_sha256: sha256_file(&proof_path)?,
        public_instances_sha256: sha256_file(&public_path)?,
    };
    let metadata_path = Path::new(output_dir).join("verify_metadata.json");
    save_json(&metadata_path.to_string_lossy(), &metadata)?;
    let run_summary_path = Path::new(output_dir).join("verify_run_summary.txt");
    let run_summary = format!(
        "\n3. Summary:\n\
           Verification: succeeded\n\
           Layout: packed, {} activation witnesses per row\n\
           Public instance columns: {} input slots + {} output slots\n\
           Public input count: {}\n\
           Public output count: {}\n\
           Proof size: {} bytes\n\
           Verify time: {:?}\n\
           Metadata: {}\n\
           Run summary: {}\n",
        PACKED_SLOTS,
        PACKED_SLOTS,
        PACKED_SLOTS,
        public.input.len(),
        public.output.len(),
        proof.len(),
        verify_time,
        metadata_path.display(),
        run_summary_path.display()
    );
    print!("{}", run_summary);
    save_text(&run_summary_path.to_string_lossy(), &run_summary)?;

    Ok(())
}
