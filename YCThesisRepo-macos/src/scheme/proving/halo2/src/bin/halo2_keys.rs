use std::{env, error::Error, ffi::OsString, path::Path};

use halo2_proofs::{halo2curves::bn256::Fr, plonk::Circuit};
use serde::Deserialize;
use serde_json::json;
use thesis_halo2::{
    circuits::{
        circuit_statistics,
        conversion::{ConversionBatch, ConversionCircuit},
        hermite::{Cell, Settings},
        hermite_batch::{BatchRow, HermiteBatchCircuit},
        public_io::PublicLayout,
    },
    keys::{load_or_create_keys, load_parameters, read_json},
};

#[derive(Deserialize)]
struct ThRequest {
    settings: Settings,
    cells: Vec<Cell>,
    conversion_batch: ConversionBatch,
    public_io: ThPublicIo,
    layout_used_rows: usize,
}

#[derive(Deserialize)]
struct ThPublicIo {
    layout: PublicLayout,
}

#[derive(Deserialize)]
struct YcRequest {
    settings: Settings,
    cells: Vec<Cell>,
    rows: Vec<BatchRow>,
    activation_slots: Option<usize>,
    public_slots: Option<usize>,
    layout_used_rows: Option<usize>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [action, scheme, request, parameters @ ..] = args.as_slice() else {
        return Err("usage: halo2_keys capacity <th|yc> <request.json> or halo2_keys prepare <th|yc> <request.json> <params.bin> <params-sha256> <key-directory>".into());
    };
    let action = action.to_str().ok_or("invalid action")?;
    let request = Path::new(request);
    match scheme.to_str() {
        Some("th") => {
            let request: ThRequest = read_json(request)?;
            let circuit =
                ConversionCircuit::new(request.settings, request.cells, request.conversion_batch)?
                    .with_public_io(request.public_io.layout)?;
            let capacity = circuit.capacity(request.layout_used_rows)?;
            run(action, "th", &circuit, capacity, parameters)
        }
        Some("yc") => {
            let request: YcRequest = read_json(request)?;
            let circuit = HermiteBatchCircuit::new(request.settings, request.cells, request.rows)?;
            let circuit = match (
                request.activation_slots,
                request.public_slots,
                request.layout_used_rows,
            ) {
                (Some(activation), Some(public), Some(rows)) => {
                    circuit.with_layout(activation, public, rows)?
                }
                (None, None, None) => circuit,
                _ => return Err("YC packing requires both slot counts and the planned rows".into()),
            };
            let capacity = circuit.capacity()?;
            run(action, "yc", &circuit, capacity, parameters)
        }
        _ => Err("expected a Halo2 scheme: th or yc".into()),
    }
}

fn run<C: Circuit<Fr>>(
    action: &str,
    name: &str,
    circuit: &C,
    (k, usable_rows): (u32, usize),
    parameters: &[OsString],
) -> Result<(), Box<dyn Error>> {
    match (action, parameters) {
        ("capacity", []) => println!("{}", json!({
            "k": k, "usable_rows": usable_rows, "circuit_statistics": circuit_statistics(circuit),
        })),
        ("prepare", [path, digest, keys]) => {
            let digest = digest.to_str().ok_or("invalid parameter fingerprint")?;
            let loaded = load_parameters(Path::new(path), k, digest)?;
            let keys = load_or_create_keys(circuit, name, &loaded, Path::new(keys))?;
            println!("{}", json!({
                "k": k, "usable_rows": usable_rows,
                "reused": keys.reused, "keys": keys.manifest,
            }));
        }
        _ => return Err("capacity takes no parameter arguments; prepare requires a parameter file, its SHA-256, and a key directory".into()),
    }
    Ok(())
}
