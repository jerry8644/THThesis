use halo2_proofs::{
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{create_proof, keygen_pk, keygen_vk, verify_proof},
    poly::{
        commitment::Params,
        kzg::{
            commitment::{KZGCommitmentScheme, ParamsKZG},
            multiopen::{ProverSHPLONK, VerifierSHPLONK},
            strategy::SingleStrategy,
        },
    },
    transcript::{
        Blake2bRead, Blake2bWrite, Challenge255, TranscriptReadBuffer, TranscriptWriterBuffer,
    },
    SerdeFormat,
};
use rand::rngs::OsRng;
use std::{
    env,
    fs::{create_dir_all, File},
    path::Path,
    time::Instant,
};

use zk_gelu::circuits::FullCircuitPacked4;
use zk_gelu::{
    compute_packed_circuit_size, load_config, load_lut, load_witness, save_json,
    save_prover_run_records, sha256_file, ProofMetadata, PublicInstances, DEFAULT_CONFIG_PATH,
    DEFAULT_OUTPUT_DIR,
};

const PACKED_SLOTS: usize = 4;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let total_start = Instant::now();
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
    println!("ZK activation/Hermite packed4 production prover");
    println!("========================================\n");

    println!("1. Loading config/data...");
    let config = load_config(config_path)?;
    let activation = config.activation_id()?.to_string();
    let lut = load_lut(&config.lut_path)?;
    let witness = load_witness(&config.witness_path)?;
    let public_instances = PublicInstances::from_witness(&witness);
    let packed_instances = public_instances.to_packed_field_instances::<Fr>(PACKED_SLOTS);
    let packed_instance_refs: Vec<&[Fr]> = packed_instances.iter().map(Vec::as_slice).collect();
    let witness_opt: Vec<Option<_>> = witness.iter().map(|w| Some(w.clone())).collect();

    println!("   Config: {}", config_path);
    println!("   Activation: {}", activation);
    println!("   LUT: {} rows from {}", lut.len(), config.lut_path);
    println!(
        "   Witness: {} values from {}",
        witness.len(),
        config.witness_path
    );
    println!("   Packed slots per row: {}", PACKED_SLOTS);
    println!(
        "   Public instance columns: {} input slots + {} output slots\n",
        PACKED_SLOTS, PACKED_SLOTS
    );

    create_dir_all(output_dir)?;
    save_json(
        &Path::new(output_dir)
            .join("public_instances.json")
            .to_string_lossy(),
        &public_instances,
    )?;

    let circuit = FullCircuitPacked4::new(lut.clone(), witness_opt);
    let lut_rows = lut.len();
    let range_table_rows = config.scale_step as usize;
    let (k, actual_rows, required_rows, packed_witness_rows) =
        compute_packed_circuit_size(lut_rows, range_table_rows, witness.len(), PACKED_SLOTS);

    println!("2. Circuit size:");
    println!("   LUT rows: {}", lut_rows);
    println!("   Range table rows: {}", range_table_rows);
    println!("   Original witness count: {}", witness.len());
    println!("   Packed witness rows: {}", packed_witness_rows);
    println!("   Required rows: {}", required_rows);
    println!("   k = {}, actual rows = {} (2^{})\n", k, actual_rows, k);

    println!("3. Loading or generating KZG params...");
    let start = Instant::now();
    let params_path = Path::new(output_dir).join("params.bin");
    let (params, params_source): (ParamsKZG<Bn256>, &str) = if params_path.exists() {
        let mut params_file = File::open(&params_path)?;
        let params = ParamsKZG::<Bn256>::read_custom(&mut params_file, SerdeFormat::Processed)?;
        if params.k() != k {
            return Err(format!(
                "cached params k={} does not match required k={}; remove {} and rerun",
                params.k(),
                k,
                params_path.display()
            )
            .into());
        }
        println!("   Reused: {}", params_path.display());
        (params, "reused")
    } else {
        let params = ParamsKZG::<Bn256>::setup(k, OsRng);
        let mut params_file = File::create(&params_path)?;
        params.write_custom(&mut params_file, SerdeFormat::Processed)?;
        println!("   Saved: {}", params_path.display());
        (params, "generated")
    };
    let params_time = start.elapsed();
    println!("   Time: {:?}\n", params_time);

    println!("4. Generating verification/proving keys...");
    let start = Instant::now();
    let vk = keygen_vk(&params, &circuit)?;
    let vk_path = Path::new(output_dir).join("vk.bin");
    let mut vk_file = File::create(&vk_path)?;
    vk.write(&mut vk_file, SerdeFormat::Processed)?;
    let pk = keygen_pk(&params, vk, &circuit)?;
    println!("   Saved: {}", vk_path.display());
    let keygen_time = start.elapsed();
    println!("   Time: {:?}\n", keygen_time);

    println!("5. Creating proof...");
    let start = Instant::now();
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
        &[packed_instance_refs.as_slice()],
        OsRng,
        &mut transcript,
    )?;

    let proof: Vec<u8> = transcript.finalize();
    let proof_path = Path::new(output_dir).join("proof.bin");
    std::fs::write(&proof_path, &proof)?;
    println!("   Saved: {}", proof_path.display());
    println!("   Proof size: {} bytes", proof.len());
    let proof_time = start.elapsed();
    println!("   Time: {:?}\n", proof_time);

    println!("6. Sanity verifying proof in prover...");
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
        pk.get_vk(),
        strategy,
        &[packed_instance_refs.as_slice()],
        &mut transcript,
    )?;
    println!("   Verification succeeded");
    let sanity_verify_time = start.elapsed();
    println!("   Time: {:?}\n", sanity_verify_time);

    let public_instances_path = Path::new(output_dir).join("public_instances.json");
    let metadata = ProofMetadata {
        config_path: config_path.to_string(),
        lut_path: config.lut_path.clone(),
        witness_path: config.witness_path.clone(),
        output_dir: output_dir.to_string(),
        activation,
        layout: "packed4".to_string(),
        packed_slots: PACKED_SLOTS,
        k,
        actual_rows,
        required_rows,
        lut_rows,
        range_table_rows,
        witness_rows: packed_witness_rows,
        original_witness_count: witness.len(),
        public_input_count: public_instances.input.len(),
        public_output_count: public_instances.output.len(),
        proof_size_bytes: proof.len(),
        params_size_bytes: std::fs::metadata(&params_path)?.len(),
        vk_size_bytes: std::fs::metadata(&vk_path)?.len(),
        public_instances_size_bytes: std::fs::metadata(&public_instances_path)?.len(),
        params_source: params_source.to_string(),
        params_time_ms: params_time.as_millis(),
        keygen_time_ms: keygen_time.as_millis(),
        proof_time_ms: proof_time.as_millis(),
        sanity_verify_time_ms: sanity_verify_time.as_millis(),
        total_time_ms: total_start.elapsed().as_millis(),
        sanity_verification_succeeded: true,
        config_sha256: sha256_file(Path::new(config_path))?,
        lut_sha256: sha256_file(Path::new(&config.lut_path))?,
        witness_sha256: sha256_file(Path::new(&config.witness_path))?,
        params_sha256: sha256_file(&params_path)?,
        vk_sha256: sha256_file(&vk_path)?,
        proof_sha256: sha256_file(&proof_path)?,
        public_instances_sha256: sha256_file(&public_instances_path)?,
    };
    let metadata_path = Path::new(output_dir).join("proof_metadata.json");
    let run_summary_path = Path::new(output_dir).join("run_summary.txt");
    let metadata_by_source_path =
        Path::new(output_dir).join(format!("proof_metadata_{}.json", params_source));
    let run_summary_by_source_path =
        Path::new(output_dir).join(format!("run_summary_{}.txt", params_source));
    let run_history_path = Path::new(output_dir).join("prover_run_history.jsonl");
    let run_summary = format!(
        "7. Summary:\n\
           Layout: packed, {} activation witnesses per row\n\
           k: {}\n\
           Actual rows: {}\n\
           Required rows: {}\n\
           LUT rows: {}\n\
           Range table rows: {}\n\
           Original witness count: {}\n\
           Packed witness rows: {}\n\
           Public instance columns: {} input slots + {} output slots\n\
           Proof size: {} bytes\n\
           Params: {} ({})\n\
           Keygen time: {:?}\n\
           Proof time: {:?}\n\
           Sanity verify time: {:?}\n\
           Total time: {:?}\n\n\
         Outputs:\n\
           params: {}\n\
           vk: {}\n\
           proof: {}\n\
           public instances: {}\n\
           metadata: {}\n\
           run summary: {}\n\
           metadata by params source: {}\n\
           run summary by params source: {}\n\
           run history: {}\n",
        PACKED_SLOTS,
        k,
        actual_rows,
        required_rows,
        lut_rows,
        range_table_rows,
        witness.len(),
        packed_witness_rows,
        PACKED_SLOTS,
        PACKED_SLOTS,
        proof.len(),
        params_path.display(),
        params_source,
        keygen_time,
        proof_time,
        sanity_verify_time,
        total_start.elapsed(),
        params_path.display(),
        vk_path.display(),
        proof_path.display(),
        public_instances_path.display(),
        metadata_path.display(),
        run_summary_path.display(),
        metadata_by_source_path.display(),
        run_summary_by_source_path.display(),
        run_history_path.display()
    );
    print!("{}", run_summary);
    save_prover_run_records(output_dir, params_source, &metadata, &run_summary)?;

    Ok(())
}
