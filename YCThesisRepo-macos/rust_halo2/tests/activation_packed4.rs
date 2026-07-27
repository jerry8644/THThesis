use halo2_proofs::{dev::MockProver, halo2curves::bn256::Fr};
use zk_gelu::circuits::FullCircuitPacked4;
use zk_gelu::{
    compute_packed_circuit_size, LutRow, PublicInstances, WitnessRow, ZkActivationConfig,
    ZkGeluConfig, BIAS, SCALE_COEFF, SCALE_IN, SCALE_STEP,
};

static MOCK_PROVER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn zero_silu_fixture() -> (Vec<LutRow>, Vec<WitnessRow>) {
    let index = (BIAS / SCALE_STEP) as usize;
    let step = SCALE_STEP as f64 / SCALE_IN as f64;
    let sigmoid = 1.0 / (1.0 + (-step).exp());
    let right_value = (step * sigmoid * SCALE_IN as f64).round() as i64;
    let right_derivative = sigmoid + step * sigmoid * (1.0 - sigmoid);
    let right_slope = (right_derivative * SCALE_COEFF as f64).round() as i64;
    let left_slope = (SCALE_COEFF / 2) as i64;
    let lut = vec![
        LutRow {
            index: 0,
            fixed_val_l: 0,
            fixed_slope_l: 0,
            fixed_val_r: 0,
            fixed_slope_r: 0,
        },
        LutRow {
            index,
            fixed_val_l: 0,
            fixed_slope_l: left_slope,
            fixed_val_r: right_value,
            fixed_slope_r: right_slope,
        },
    ];
    let witness = vec![WitnessRow {
        input_int: 0,
        index,
        offset: 0,
        v_l: 0,
        m_l: left_slope,
        v_r: right_value,
        m_r: right_slope,
        hermite_output_int: 0,
        hermite_remainder_int: 0,
    }];
    (lut, witness)
}

fn circuit(lut: Vec<LutRow>, witness: &[WitnessRow]) -> FullCircuitPacked4<Fr> {
    FullCircuitPacked4::new(lut, witness.iter().cloned().map(Some).collect())
}

fn public_instances(witness: &[WitnessRow]) -> Vec<Vec<Fr>> {
    PublicInstances::from_witness(witness).to_packed_field_instances::<Fr>(4)
}

fn mock_k(lut_rows: usize, witness_count: usize) -> u32 {
    compute_packed_circuit_size(lut_rows, SCALE_STEP as usize, witness_count, 4).0
}

#[test]
fn small_silu_fixture_passes_packed4_mock_prover() {
    let _guard = MOCK_PROVER_LOCK.lock().unwrap();
    let (lut, witness) = zero_silu_fixture();
    let k = mock_k(lut.len(), witness.len());
    let prover = MockProver::run(k, &circuit(lut, &witness), public_instances(&witness))
        .expect("packed4 MockProver should build");

    prover.assert_satisfied();
}

#[test]
fn changed_public_output_is_rejected() {
    let _guard = MOCK_PROVER_LOCK.lock().unwrap();
    let (lut, witness) = zero_silu_fixture();
    let k = mock_k(lut.len(), witness.len());
    let mut public = public_instances(&witness);
    public[1][0] = Fr::from(1);
    let prover = MockProver::run(k, &circuit(lut, &witness), public)
        .expect("packed4 MockProver should build");

    assert!(prover.verify().is_err());
}

#[test]
fn changed_hermite_remainder_is_rejected() {
    let _guard = MOCK_PROVER_LOCK.lock().unwrap();
    let (lut, mut witness) = zero_silu_fixture();
    witness[0].hermite_remainder_int = 1;
    let k = mock_k(lut.len(), witness.len());
    let prover = MockProver::run(k, &circuit(lut, &witness), public_instances(&witness))
        .expect("packed4 MockProver should build");

    assert!(prover.verify().is_err());
}

#[test]
fn changed_lut_parameter_is_rejected() {
    let _guard = MOCK_PROVER_LOCK.lock().unwrap();
    let (mut lut, witness) = zero_silu_fixture();
    lut[1].fixed_val_l = 1;
    let k = mock_k(lut.len(), witness.len());
    let prover = MockProver::run(k, &circuit(lut, &witness), public_instances(&witness))
        .expect("packed4 MockProver should build");

    assert!(prover.verify().is_err());
}

fn compiled_silu_config() -> ZkActivationConfig {
    let radius = (BIAS / SCALE_IN) as f64;
    ZkActivationConfig {
        scale_in: SCALE_IN,
        scale_step: SCALE_STEP,
        bias: BIAS,
        scale_coeff: SCALE_COEFF,
        lut_path: "lut.json".to_string(),
        witness_path: "witness.json".to_string(),
        input_range: [-radius, radius],
        activation: "silu".to_string(),
        target_activation: Some("silu".to_string()),
        approximation: "cubic_hermite".to_string(),
        budget: Some(SCALE_STEP),
        layout: Some("packed4".to_string()),
        packed_slots: Some(4),
    }
}

#[test]
fn activation_config_matches_compiled_constants() {
    let config = compiled_silu_config();
    config.validate().expect("canonical config should validate");
    assert_eq!(config.activation_id().unwrap(), "silu");

    let compatibility_name: ZkGeluConfig = config.clone();
    compatibility_name
        .validate()
        .expect("the historical type alias should remain usable");

    let mut changed = config;
    changed.scale_in += 1;
    assert!(changed.validate_against_constants().is_err());
}

#[test]
fn legacy_gelu_metadata_remains_valid() {
    let mut config = compiled_silu_config();
    config.activation = "gelu".to_string();
    config.target_activation = Some("erf".to_string());

    config
        .validate()
        .expect("legacy GELU metadata should remain compatible");
    assert_eq!(config.activation_id().unwrap(), "gelu_erf");
}
