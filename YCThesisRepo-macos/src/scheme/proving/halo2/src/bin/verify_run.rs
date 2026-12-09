use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    path::Path,
    time::Instant,
};

use halo2_proofs::{
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{verify_proof, Circuit},
    poly::kzg::{
        commitment::KZGCommitmentScheme, multiopen::VerifierSHPLONK, strategy::SingleStrategy,
    },
    transcript::{Blake2bRead, Challenge255, TranscriptReadBuffer},
};
use serde::Deserialize;
use serde_json::{json, Value};
use thesis_halo2::{
    circuits::{
        conversion::{ConversionCircuit, ConversionParameters},
        hermite::{Cell, Settings},
        hermite_batch::{BatchParameters, HermiteBatchCircuit},
        public_io::{pack_public_pairs, PublicPair},
    },
    keys::{load_parameters, read_json, read_trusted_verification_key, read_verified, KeyManifest},
};

#[derive(Deserialize)]
struct RunResult {
    schema_version: u32,
    framework: String,
    k: u32,
    keys: KeyManifest,
    files_sha256: BTreeMap<String, String>,
    rounds: Vec<Round>,
}

#[derive(Deserialize)]
struct Round {
    round: usize,
    sequence: usize,
    warmup: bool,
    proof: String,
    proof_sha256: String,
    proof_size: usize,
}

#[derive(Deserialize)]
struct Request {
    settings: Settings,
    cells: Vec<Cell>,
    conversion_batch: Option<ConversionSlots>,
    public_io: Option<ThPublicIo>,
    rows: Option<Vec<PublicPair>>,
    activation_slots: Option<usize>,
    public_slots: Option<usize>,
}

#[derive(Deserialize)]
struct ConversionSlots {
    representative_slots: usize,
    conversion_slots: usize,
}

#[derive(Deserialize)]
struct ThPublicIo {
    layout: PublicLayout,
    pairs: Vec<PublicPair>,
}

#[derive(Deserialize)]
struct PublicLayout {
    slots: usize,
    inputs: Vec<i64>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [directory, manifest, override_args @ ..] = args.as_slice() else {
        return Err(
            "usage: verify_run <run-directory> <trusted-key-manifest> [public-pairs.json]".into(),
        );
    };
    let override_pairs = match override_args {
        [] => None,
        [path] => Some(read_json(Path::new(path))?),
        _ => return Err("at most one public-pair file may be provided".into()),
    };
    let directory = Path::new(directory);
    let run: RunResult = read_json(&directory.join("run_result.json"))?;
    let trusted: KeyManifest = read_json(Path::new(manifest))?;
    trusted.check_backend(&run.framework, run.k)?;
    if run.schema_version != 1 || run.keys != trusted {
        return Err("the saved run does not match the trusted F18 key manifest".into());
    }
    if run.files_sha256.get("params.bin") != Some(&trusted.params_sha256)
        || run.files_sha256.get("verification_key.bin") != Some(&trusted.verification_key_sha256)
    {
        return Err("the saved parameter or verification key fingerprint differs from F18".into());
    }
    let mut sequences = BTreeSet::new();
    if run.rounds.is_empty()
        || run.rounds.iter().enumerate().any(|(index, round)| {
            round.warmup
                || round.round != index + 1
                || !sequences.insert(round.sequence)
                || round.proof != format!("proof-{:03}.bin", round.sequence)
        })
    {
        return Err("invalid saved measured round list".into());
    }
    let expected = run
        .files_sha256
        .get("circuit_input.json")
        .ok_or("missing circuit input fingerprint")?;
    let request: Request = serde_json::from_slice(&read_verified(
        &directory.join("circuit_input.json"),
        expected,
    )?)?;
    let first = *request
        .cells
        .first()
        .ok_or("the saved Hermite table is empty")?;

    let results = match run.framework.as_str() {
        "th" => {
            let batch = request
                .conversion_batch
                .ok_or("missing TH conversion slot counts")?;
            let io = request.public_io.ok_or("missing TH public values")?;
            if !io
                .layout
                .inputs
                .iter()
                .copied()
                .eq(io.pairs.iter().map(|pair| pair.input))
            {
                return Err("the TH public input order differs from the saved positions".into());
            }
            let public = use_public_pairs(io.pairs, override_pairs, io.layout.slots)?;
            let params = ConversionParameters::public_layout(
                request.settings,
                first,
                batch.representative_slots,
                batch.conversion_slots,
                io.layout.slots,
            );
            verify::<ConversionCircuit>(directory, &trusted, &run.rounds, public, params)?
        }
        "yc" => {
            let slots = request.public_slots.ok_or("missing YC public slot count")?;
            let activation = request
                .activation_slots
                .ok_or("missing YC activation slot count")?;
            let saved = request.rows.ok_or("missing YC public values")?;
            let public = use_public_pairs(saved, override_pairs, slots)?;
            let params = BatchParameters::public_layout(request.settings, first, activation, slots);
            verify::<HermiteBatchCircuit>(directory, &trusted, &run.rounds, public, params)?
        }
        _ => return Err("this verifier requires a TH or YC Halo2 run".into()),
    };
    println!(
        "{}",
        json!({
            "schema_version": 1, "framework": run.framework, "k": run.k,
            "params_sha256": trusted.params_sha256, "verification_key_sha256": trusted.verification_key_sha256,
            "passed": results.iter().all(|round| round["verified"] == true), "rounds": results,
        })
    );
    Ok(())
}

fn use_public_pairs(
    saved: Vec<PublicPair>,
    supplied: Option<Vec<PublicPair>>,
    slots: usize,
) -> Result<Vec<Vec<Fr>>, &'static str> {
    let count = saved.len();
    let pairs = supplied.unwrap_or(saved);
    if count != pairs.len() {
        return Err("the public pair count must match the saved position count");
    }
    pack_public_pairs(&pairs, slots)
}

fn verify<C: Circuit<Fr>>(
    directory: &Path,
    trusted: &KeyManifest,
    rounds: &[Round],
    public: Vec<Vec<Fr>>,
    circuit_params: C::Params,
) -> Result<Vec<Value>, Box<dyn Error>> {
    let params = load_parameters(
        &directory.join("params.bin"),
        trusted.k,
        &trusted.params_sha256,
    )?;
    let vk = read_trusted_verification_key::<C>(
        &directory.join("verification_key.bin"),
        trusted,
        circuit_params,
    )?;
    let instances: Vec<_> = public.iter().map(Vec::as_slice).collect();
    let mut results = Vec::with_capacity(rounds.len());
    for round in rounds {
        let result = (|| -> Result<f64, Box<dyn Error>> {
            let proof = read_verified(&directory.join(&round.proof), &round.proof_sha256)?;
            if proof.len() != round.proof_size {
                return Err("the proof size differs from the saved round".into());
            }
            let mut transcript =
                Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(proof.as_slice());
            let start = Instant::now();
            verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<'_, Bn256>, _, _, _>(
                &params.params,
                &vk,
                SingleStrategy::new(&params.params),
                &[&instances],
                &mut transcript,
            )
            .map_err(|error| format!("Halo2 rejected the proof: {error}"))?;
            Ok(start.elapsed().as_secs_f64())
        })();
        let report = match result {
            Ok(seconds) => {
                json!({"round": round.round, "proof": round.proof, "verified": true, "verification_time": seconds})
            }
            Err(error) => {
                json!({"round": round.round, "proof": round.proof, "verified": false, "reason": error.to_string()})
            }
        };
        results.push(report);
    }
    Ok(results)
}
