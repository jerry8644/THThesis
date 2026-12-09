use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

use halo2_proofs::{
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{create_proof, verify_proof, Circuit},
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
use serde::Deserialize;
use serde_json::{json, Value};
use thesis_halo2::{
    circuits::{
        circuit_statistics,
        conversion::{ConversionBatch, ConversionCircuit},
        hermite::{Cell, Settings},
        hermite_batch::{BatchRow, HermiteBatchCircuit},
        public_io::{PublicLayout, PublicPair},
    },
    keys::{
        file_sha256, load_or_create_keys, read_json, write_parameters, write_verification_key,
        Parameters,
    },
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
    pairs: Vec<PublicPair>,
}

#[derive(Deserialize)]
struct YcRequest {
    settings: Settings,
    cells: Vec<Cell>,
    rows: Vec<BatchRow>,
    activation_slots: usize,
    public_slots: usize,
    layout_used_rows: usize,
}

struct Group<'a> {
    scheme: &'a str,
    keys: &'a Path,
    directory: &'a Path,
}

#[derive(Deserialize)]
struct Round {
    sequence: u64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [scheme, request, keys, directory] = args.as_slice() else {
        return Err(
            "usage: experiment <th|yc> <request.json> <key-directory> <staging directory>".into(),
        );
    };
    let group = Group {
        scheme: scheme.to_str().ok_or("invalid scheme")?,
        keys: Path::new(keys),
        directory: Path::new(directory),
    };
    let request = Path::new(request);
    match group.scheme {
        "th" => {
            let request: ThRequest = read_json(request)?;
            let circuit =
                ConversionCircuit::new(request.settings, request.cells, request.conversion_batch)?
                    .with_public_io(request.public_io.layout)?;
            let capacity = circuit.capacity(request.layout_used_rows)?;
            let public = circuit.public_instances(&request.public_io.pairs)?;
            run(&group, circuit, public, capacity)
        }
        "yc" => {
            let request: YcRequest = read_json(request)?;
            let circuit = HermiteBatchCircuit::new(request.settings, request.cells, request.rows)?
                .with_layout(
                    request.activation_slots,
                    request.public_slots,
                    request.layout_used_rows,
                )?;
            let capacity = circuit.capacity()?;
            let public = circuit.public_instances()?;
            run(&group, circuit, public, capacity)
        }
        _ => Err("the Halo2 experiment worker requires th or yc".into()),
    }
}

fn run<C: Circuit<Fr>>(
    group: &Group<'_>,
    circuit: C,
    public: Vec<Vec<Fr>>,
    (k, usable_rows): (u32, usize),
) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let params_path = group.directory.join("params.bin");
    let params = ParamsKZG::<Bn256>::setup(k, OsRng);
    write_parameters(&params_path, &params)?;
    let sha256 = file_sha256(&params_path)?;
    let parameters = Parameters { params, sha256 };
    let parameter_setup_time = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let keys = load_or_create_keys(&circuit, group.scheme, &parameters, group.keys)?;
    let key_preparation_time = start.elapsed().as_secs_f64();
    let genkeys_time = if keys.reused {
        0.0
    } else {
        key_preparation_time
    };

    if file_sha256(&params_path)? != keys.manifest.params_sha256 {
        return Err("saved parameters differ from the parameters used to prepare keys".into());
    }
    write_verification_key(
        &group.directory.join("verification_key.bin"),
        keys.proving.get_vk(),
    )?;
    send(json!({
        "k": k, "usable_rows": usable_rows, "genkeys_time": genkeys_time,
        "key_preparation_time": key_preparation_time, "parameter_load_time": 0.0,
        "parameter_setup_time": parameter_setup_time, "parameter_source": "local",
        "keys_reused": keys.reused, "keys": keys.manifest,
        "circuit_statistics": circuit_statistics(&circuit),
    }))?;

    let public: Vec<_> = public.iter().map(Vec::as_slice).collect();
    let circuits = [circuit];
    for line in io::stdin().lock().lines() {
        let round: Round = serde_json::from_str(&line?)?;
        let filename = format!("proof-{:03}.bin", round.sequence);
        let path = group.directory.join(&filename);
        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(Vec::new());
        let start = Instant::now();
        create_proof::<KZGCommitmentScheme<Bn256>, ProverSHPLONK<'_, Bn256>, _, _, _, _>(
            &parameters.params,
            &keys.proving,
            &circuits,
            &[&public],
            OsRng,
            &mut transcript,
        )?;
        let proof = transcript.finalize();
        let proving_time = start.elapsed().as_secs_f64();

        let mut transcript =
            Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(proof.as_slice());
        let start = Instant::now();
        verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<'_, Bn256>, _, _, _>(
            &parameters.params,
            keys.proving.get_vk(),
            SingleStrategy::new(&parameters.params),
            &[&public],
            &mut transcript,
        )
        .map_err(|error| format!("proof verification failed: {error}"))?;
        let verification_time = start.elapsed().as_secs_f64();
        File::create_new(&path)?.write_all(&proof)?;
        send(json!({
            "sequence": round.sequence, "proving_time": proving_time, "verification_time": verification_time,
            "proof_size": proof.len(), "proof": filename, "proof_sha256": file_sha256(&path)?,
            "verified": true,
        }))?;
    }
    Ok(())
}

fn send(value: Value) -> Result<(), Box<dyn Error>> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{value}")?;
    stdout.flush()?;
    Ok(())
}
