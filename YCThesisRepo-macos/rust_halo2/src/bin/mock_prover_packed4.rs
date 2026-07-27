use halo2_proofs::{dev::MockProver, halo2curves::bn256::Fr};
use serde::Serialize;
use std::{env, path::Path, time::Instant};

use zk_gelu::circuits::FullCircuitPacked4;
use zk_gelu::{
    compute_packed_circuit_size, load_config, load_lut, load_witness, save_json, PublicInstances,
    DEFAULT_CONFIG_PATH,
};

const PACKED_SLOTS: usize = 4;

#[derive(Serialize)]
struct MockProverMetadata {
    config_path: String,
    activation: String,
    layout: String,
    packed_slots: usize,
    k: u32,
    actual_rows: usize,
    required_rows: usize,
    lut_rows: usize,
    range_table_rows: usize,
    witness_count: usize,
    packed_witness_rows: usize,
    public_input_count: usize,
    public_output_count: usize,
    verify_succeeded: bool,
    elapsed_ms: u128,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let config_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or(DEFAULT_CONFIG_PATH);
    let metadata_path = args.get(2).map(String::as_str);
    let started = Instant::now();

    println!("ZK activation/Hermite packed4 MockProver");
    let config = load_config(config_path)?;
    let activation = config.activation_id()?.to_string();
    let lut = load_lut(&config.lut_path)?;
    let witness = load_witness(&config.witness_path)?;
    let public = PublicInstances::from_witness(&witness);
    let instances = public.to_packed_field_instances::<Fr>(PACKED_SLOTS);
    let witness_count = witness.len();
    let circuit = FullCircuitPacked4::new(lut.clone(), witness.into_iter().map(Some).collect());

    let range_table_rows = config.scale_step as usize;
    let (k, actual_rows, required_rows, packed_witness_rows) =
        compute_packed_circuit_size(lut.len(), range_table_rows, witness_count, PACKED_SLOTS);
    println!("Config: {config_path}");
    println!("Activation: {activation}");
    println!("LUT rows: {}", lut.len());
    println!("Witness count: {witness_count}");
    println!("Packed witness rows: {packed_witness_rows}");
    println!("k: {k} ({actual_rows} actual rows)");

    let prover = MockProver::run(k, &circuit, instances)?;
    if let Err(failures) = prover.verify() {
        return Err(
            format!("packed4 MockProver rejected the canonical artifacts: {failures:?}").into(),
        );
    }
    let elapsed = started.elapsed();
    println!("MockProver verification succeeded in {elapsed:?}");

    if let Some(path) = metadata_path {
        if let Some(parent) = Path::new(path).parent() {
            std::fs::create_dir_all(parent)?;
        }
        let metadata = MockProverMetadata {
            config_path: config_path.to_string(),
            activation,
            layout: "packed4".to_string(),
            packed_slots: PACKED_SLOTS,
            k,
            actual_rows,
            required_rows,
            lut_rows: lut.len(),
            range_table_rows,
            witness_count,
            packed_witness_rows,
            public_input_count: public.input.len(),
            public_output_count: public.output.len(),
            verify_succeeded: true,
            elapsed_ms: elapsed.as_millis(),
        };
        save_json(path, &metadata)?;
        println!("Metadata: {path}");
    }

    Ok(())
}
