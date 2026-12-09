pub mod conversion;
pub mod hermite;
pub mod hermite_batch;
pub mod public_io;

use halo2_proofs::{
    halo2curves::bn256::Fr,
    plonk::{Circuit, ConstraintSystem},
};
use serde::Serialize;

#[derive(Serialize)]
pub struct CircuitStatistics {
    advice_columns: usize,
    fixed_columns: usize,
    instance_columns: usize,
    lookup_arguments: usize,
    degree: usize,
}

pub fn circuit_statistics<C: Circuit<Fr>>(circuit: &C) -> CircuitStatistics {
    let mut meta = ConstraintSystem::default();
    C::configure_with_params(&mut meta, circuit.params());
    CircuitStatistics {
        advice_columns: meta.num_advice_columns(),
        fixed_columns: meta.num_fixed_columns(),
        instance_columns: meta.num_instance_columns(),
        lookup_arguments: meta.lookups().len(),
        degree: meta.degree(),
    }
}
