use std::{
    env,
    error::Error,
    ffi::OsString,
    fs::{self, File},
    io::Write,
    path::Path,
};

use halo2_proofs::{
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{create_proof, keygen_pk, keygen_vk, verify_proof, Circuit},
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
use serde::{Deserialize, Serialize};
use serde_json::json;
use thesis_halo2::{
    circuits::{
        hermite::{Cell, Settings},
        hermite_batch::{BatchRow, HermiteBatchCircuit},
    },
    keys::{
        bytes_sha256, file_sha256, load_or_create_keys, load_parameters, load_verification_key,
        read_json, read_verified, write_json, write_parameters, write_verification_key, BACKEND,
    },
};

#[derive(Deserialize)]
struct Request {
    settings: Settings,
    cells: Vec<Cell>,
    rows: Vec<BatchRow>,
    k: Option<u32>,
}

#[derive(Serialize, Deserialize)]
struct ProofRecord {
    schema_version: u32,
    backend: String,
    k: u32,
    circuit_input_sha256: String,
    params_sha256: String,
    verification_key_sha256: String,
    proof_sha256: String,
    proving_key_sha256: Option<String>,
}

#[derive(Deserialize)]
struct LegacyReceipt {
    verified: bool,
    sha256: LegacyFingerprints,
}

#[derive(Deserialize)]
struct LegacyFingerprints {
    #[serde(rename = "circuit_input.json")]
    circuit_input: String,
    #[serde(rename = "params.bin")]
    parameters: String,
    #[serde(rename = "verification_key.bin")]
    verification_key: String,
    #[serde(rename = "proof.bin")]
    proof: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [action, directory, extra @ ..] = args.as_slice() else {
        return Err("usage: hermite_proof <prove|verify> <reference directory> [params.bin params-sha256 key-directory]".into());
    };
    let directory = Path::new(directory);
    match action.to_str() {
        Some("prove") => prove(directory, extra),
        Some("verify") if extra.is_empty() => verify(directory),
        _ => Err("expected prove or verify; only prove accepts parameter arguments".into()),
    }
}

fn prove(directory: &Path, extra: &[OsString]) -> Result<(), Box<dyn Error>> {
    if [
        "params.bin",
        "verification_key.bin",
        "proof.bin",
        "proof_manifest.json",
    ]
    .iter()
    .any(|name| directory.join(name).symlink_metadata().is_ok())
    {
        return Err("a proof artifact already exists in this directory".into());
    }
    let input_path = directory.join("circuit_input.json");
    let input_bytes = fs::read(&input_path)?;
    let request: Request = serde_json::from_slice(&input_bytes)?;
    let input_sha256 = bytes_sha256(&input_bytes);
    let count = request.rows.len();
    let circuit = HermiteBatchCircuit::new(request.settings, request.cells, request.rows)?;
    let (k, usable_rows) = circuit.capacity()?;
    let (params, pk, proving_key_sha256) = match extra {
        [] => {
            // F17 standalone replay uses local parameters for its acceptance run.
            let params = ParamsKZG::<Bn256>::setup(k, OsRng);
            let empty = circuit.without_witnesses();
            let vk = keygen_vk(&params, &empty)?;
            let pk = keygen_pk(&params, vk, &empty)?;
            (params, pk, None)
        }
        [path, digest, key_directory] => {
            let digest = digest.to_str().ok_or("invalid parameter fingerprint")?;
            let params = load_parameters(Path::new(path), k, digest)?;
            let keys = load_or_create_keys(&circuit, "yc", &params, Path::new(key_directory))?;
            (
                params.params,
                keys.proving,
                Some(keys.manifest.proving_key_sha256),
            )
        }
        _ => {
            return Err("provide a parameter file, its SHA-256 and a key directory together".into())
        }
    };
    let public = circuit.public_instances()?;
    let instances = [public[0].as_slice(), public[1].as_slice()];
    let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<G1Affine>>::init(Vec::new());
    create_proof::<KZGCommitmentScheme<Bn256>, ProverSHPLONK<'_, Bn256>, _, _, _, _>(
        &params,
        &pk,
        &[circuit],
        &[&instances],
        OsRng,
        &mut transcript,
    )?;
    let proof = transcript.finalize();
    let params_path = directory.join("params.bin");
    let key_path = directory.join("verification_key.bin");
    let proof_path = directory.join("proof.bin");
    write_parameters(&params_path, &params)?;
    write_verification_key(&key_path, pk.get_vk())?;
    File::create_new(&proof_path)?.write_all(&proof)?;
    write_json(
        &directory.join("proof_manifest.json"),
        &ProofRecord {
            schema_version: 1,
            backend: BACKEND.into(),
            k,
            circuit_input_sha256: input_sha256,
            params_sha256: file_sha256(&params_path)?,
            verification_key_sha256: file_sha256(&key_path)?,
            proof_sha256: file_sha256(&proof_path)?,
            proving_key_sha256,
        },
    )?;
    println!(
        "{}",
        json!({"positions": count, "k": k, "usable_rows": usable_rows, "proof_bytes": proof.len()})
    );
    Ok(())
}

fn read_proof_record(directory: &Path) -> Result<(ProofRecord, Request), Box<dyn Error>> {
    let manifest_path = directory.join("proof_manifest.json");
    let input_path = directory.join("circuit_input.json");
    match manifest_path.symlink_metadata() {
        Ok(_) => {
            let record: ProofRecord = read_json(&manifest_path)?;
            if record.schema_version != 1 || record.backend != BACKEND {
                return Err(
                    "the saved proof uses an unsupported backend or manifest version".into(),
                );
            }
            let request =
                serde_json::from_slice(&read_verified(&input_path, &record.circuit_input_sha256)?)?;
            Ok((record, request))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let receipt: LegacyReceipt = read_json(&directory.join("verification.json"))?;
            if !receipt.verified {
                return Err("the earlier verification receipt was unsuccessful".into());
            }
            let sha256 = receipt.sha256;
            let request: Request =
                serde_json::from_slice(&read_verified(&input_path, &sha256.circuit_input)?)?;
            let k = request
                .k
                .ok_or("the historical proof is missing its recorded k")?;
            Ok((
                ProofRecord {
                    schema_version: 1,
                    backend: BACKEND.into(),
                    k,
                    circuit_input_sha256: sha256.circuit_input,
                    params_sha256: sha256.parameters,
                    verification_key_sha256: sha256.verification_key,
                    proof_sha256: sha256.proof,
                    proving_key_sha256: None,
                },
                request,
            ))
        }
        Err(error) => Err(error.into()),
    }
}

fn verify(directory: &Path) -> Result<(), Box<dyn Error>> {
    let (record, request) = read_proof_record(directory)?;
    let count = request.rows.len();
    let circuit = HermiteBatchCircuit::new(request.settings, request.cells, request.rows)?;
    let params = load_parameters(
        &directory.join("params.bin"),
        record.k,
        &record.params_sha256,
    )?;
    let vk = load_verification_key(
        &circuit,
        &params,
        &directory.join("verification_key.bin"),
        &record.verification_key_sha256,
    )?;
    let proof = read_verified(&directory.join("proof.bin"), &record.proof_sha256)?;
    let mut public = circuit.public_instances()?;
    let instances = [public[0].as_slice(), public[1].as_slice()];
    let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(proof.as_slice());
    verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<'_, Bn256>, _, _, _>(
        &params.params,
        &vk,
        SingleStrategy::new(&params.params),
        &[&instances],
        &mut transcript,
    )?;

    public[1][0] += Fr::from(1);
    let wrong = [public[0].as_slice(), public[1].as_slice()];
    let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(proof.as_slice());
    if verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<'_, Bn256>, _, _, _>(
        &params.params,
        &vk,
        SingleStrategy::new(&params.params),
        &[&wrong],
        &mut transcript,
    )
    .is_ok()
    {
        return Err("the verifier accepted a modified public output".into());
    }
    println!(
        "{}",
        json!({"positions": count, "verified": true, "wrong_output_rejected": true, "verification_key_matches": true})
    );
    Ok(())
}
