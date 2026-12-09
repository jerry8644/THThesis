use std::{
    collections::HashMap,
    env,
    error::Error,
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{pairing::Pairing, CurveGroup, Group};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{One, UniformRand, Zero};
use ndarray::{arr0, arr1, ArrayD};
use rand::{
    rngs::{OsRng, StdRng},
    SeedableRng,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sha3::Keccak256;
use zk_torch::basic_block::{cq2::CQ2BasicBlock, BasicBlock, Data, DataEnc, SRS};

const BACKEND: &str = "zk-torch-cq2-63b9c68960f3ca84026d89428dd6d8129e930d53";
type NativeProof = (Vec<G1Affine>, Vec<G2Affine>, Vec<Fr>);

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Pair {
    input: i64,
    output: i64,
}

#[derive(Deserialize)]
struct Request {
    table: Vec<Pair>,
    pairs: Vec<Pair>,
    settings: Settings,
}

#[derive(Deserialize)]
struct Settings {
    activation: String,
    input_scale: u64,
    output_scale: u64,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Manifest {
    schema_version: u32,
    backend: String,
    circuit: String,
    params_sha256: String,
    verification_key_sha256: String,
}

#[derive(Deserialize)]
struct Round {
    sequence: usize,
}

#[derive(Deserialize)]
struct SavedRound {
    round: usize,
    sequence: usize,
    proof: String,
    proof_sha256: String,
    proof_size: usize,
}

#[derive(Deserialize)]
struct SavedRun {
    schema_version: u32,
    framework: String,
    keys: Manifest,
    rounds: Vec<SavedRound>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [action, path, size] if action == "local-parameters" => {
            generate_parameters(Path::new(path), size.parse()?)
        }
        [action, request, params, digest, keys, output] if action == "prove" => prove(
            Path::new(request),
            Path::new(params),
            digest,
            Path::new(keys),
            Path::new(output),
        ),
        [action, output, trusted] if action == "verify" => {
            verify(Path::new(output), Path::new(trusted), None)
        }
        [action, output, trusted, public] if action == "verify" => verify(
            Path::new(output),
            Path::new(trusted),
            Some(read_json(Path::new(public))?),
        ),
        _ => Err("usage: thesis_zktorch <local-parameters|prove|verify> ...".into()),
    }
}

fn generate_parameters(path: &Path, table_size: usize) -> Result<(), Box<dyn Error>> {
    if !table_size.is_power_of_two() || table_size < 2 {
        return Err(
            "the native lookup table size must be a power of two of at least two rows".into(),
        );
    }
    let secret = Fr::rand(&mut OsRng);
    let powers = std::iter::successors(Some(Fr::one()), |power| Some(*power * secret))
        .take(2 * table_size)
        .collect::<Vec<_>>();
    let g1: Vec<_> = powers
        .par_iter()
        .map(|power| (G1Projective::generator() * power).into_affine())
        .collect();
    let g2: Vec<_> = powers
        .par_iter()
        .map(|power| (G2Projective::generator() * power).into_affine())
        .collect();
    let mut writer = BufWriter::new(File::create_new(path)?);
    (g1, g2).serialize_compressed(&mut writer)?;
    writer.flush()?;
    Ok(())
}

fn load_parameters(bytes: &[u8], table_size: usize) -> Result<SRS, Box<dyn Error>> {
    let mut reader = bytes;
    let (g1, g2) = <(Vec<G1Affine>, Vec<G2Affine>)>::deserialize_compressed(&mut reader)?;
    if !reader.is_empty() || g1.len() != 2 * table_size || g2.len() != g1.len() {
        return Err("native parameter capacity differs from the direct lookup table".into());
    }
    let blind = g1.len() - 1;
    Ok(SRS {
        Y1A: g1[blind],
        Y2A: g2[blind],
        Y1P: g1[blind].into(),
        Y2P: g2[blind].into(),
        X1P: g1.iter().map(|point| (*point).into()).collect(),
        X2P: g2.iter().map(|point| (*point).into()).collect(),
        X1A: g1,
        X2A: g2,
    })
}

fn prove(
    request: &Path,
    params: &Path,
    expected: &str,
    keys: &Path,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    let Request {
        table,
        pairs,
        settings,
    } = read_json(request)?;
    validate(&table, &pairs)?;
    validate_gelu_table(&table, &settings)?;
    let time = Instant::now();
    let param_bytes = fs::read(params)?;
    if digest(&param_bytes) != expected {
        return Err("native parameters do not match the configured fingerprint".into());
    }
    let srs = load_parameters(&param_bytes, table.len())?;
    let parameter_load_time = time.elapsed().as_secs_f64();
    let time = Instant::now();
    let table_bytes = serde_json::to_vec(&table)?;
    let manifest = Manifest {
        schema_version: 1,
        backend: BACKEND.into(),
        circuit: "zktorch".into(),
        params_sha256: expected.into(),
        verification_key_sha256: digest(&table_bytes),
    };
    let key_file = keys.join("manifest.json");
    let reused = keys.symlink_metadata().is_ok();
    if reused {
        if read_json::<Manifest>(&key_file)? != manifest {
            return Err(
                "saved native verification data belongs to a different table or parameters".into(),
            );
        }
    } else {
        if let Some(parent) = keys.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(keys)?;
        File::create_new(&key_file)?.write_all(&serde_json::to_vec(&manifest)?)?;
    }
    let block = CQ2BasicBlock {
        n: table.len(),
        setup: None,
    };
    let model = arr1(&public_data(&table, &srs)).into_dyn();
    let model_enc = model.map(|data| DataEnc::new(&srs, data));
    let (g1, g2, polys) = block.setup(&srs, &model);
    let setup_g1 = g1.iter().map(|g| (*g).into()).collect();
    let setup_g2 = g2.iter().map(|g| (*g).into()).collect();
    let genkeys_time = time.elapsed().as_secs_f64();
    File::create_new(output.join("params.bin"))?.write_all(&param_bytes)?;
    File::create_new(output.join("verification_key.bin"))?.write_all(&table_bytes)?;
    send(
        json!({"k": null, "usable_rows": null, "genkeys_time": genkeys_time,
        "key_preparation_time": genkeys_time, "parameter_load_time": parameter_load_time,
        "keys_reused": reused, "keys": manifest,
        "circuit_statistics": {"direct_lookup_rows": table.len(), "chunks": pairs.len().div_ceil(table.len())}}),
    )?;

    let chunks: Vec<_> = pairs
        .chunks(table.len())
        .map(|pairs| {
            let mut padded = pairs.to_vec();
            padded.resize(table.len(), table[0]);
            public_data(&padded, &srs).map(|data| arr0(data).into_dyn())
        })
        .collect();
    for line in io::stdin().lock().lines() {
        let round: Round = serde_json::from_str(&line?)?;
        let time = Instant::now();
        let mut proofs: Vec<NativeProof> = Vec::new();
        let cache = Arc::new(Mutex::new(HashMap::new()));
        for (index, chunk) in chunks.iter().enumerate() {
            let encoded = chunk
                .each_ref()
                .map(|values| values.map(|data| DataEnc::new(&srs, data)));
            let mut rng = transcript(&model_enc, &encoded, index, pairs.len())?;
            let (g1, g2, scalars) = block.prove(
                &srs,
                (&setup_g1, &setup_g2, &polys),
                &model,
                &chunk.iter().collect(),
                &vec![],
                &mut rng,
                cache.clone(),
            );
            proofs.push((
                g1.iter().map(|g| (*g).into()).collect(),
                g2.iter().map(|g| (*g).into()).collect(),
                scalars,
            ));
        }
        let mut bytes = Vec::new();
        proofs.serialize_compressed(&mut bytes)?;
        let proving_time = time.elapsed().as_secs_f64();
        let time = Instant::now();
        verify_proofs(&srs, &table, &pairs, &model_enc, &bytes)?;
        let verification_time = time.elapsed().as_secs_f64();
        let proof = format!("proof-{:03}.bin", round.sequence);
        File::create_new(output.join(&proof))?.write_all(&bytes)?;
        send(
            json!({"proof":proof,"proof_sha256":digest(&bytes),"proof_size":bytes.len(),
            "sequence":round.sequence,"proving_time":proving_time,"verification_time":verification_time,"verified":true}),
        )?;
    }
    Ok(())
}

fn verify(
    directory: &Path,
    trusted: &Path,
    override_pairs: Option<Vec<Pair>>,
) -> Result<(), Box<dyn Error>> {
    let saved: SavedRun = read_json(&directory.join("run_result.json"))?;
    let trusted: Manifest = read_json(trusted)?;
    if saved.schema_version != 1
        || saved.framework != "zktorch"
        || saved.keys != trusted
        || trusted.schema_version != 1
        || trusted.circuit != "zktorch"
        || trusted.backend != BACKEND
        || saved.rounds.is_empty()
    {
        return Err("the native run does not match the trusted key manifest".into());
    }
    let table_bytes = fs::read(directory.join("verification_key.bin"))?;
    let param_bytes = fs::read(directory.join("params.bin"))?;
    if digest(&table_bytes) != trusted.verification_key_sha256
        || digest(&param_bytes) != trusted.params_sha256
    {
        return Err(
            "native verification table or parameters do not match the trusted fingerprints".into(),
        );
    }
    let table: Vec<Pair> = serde_json::from_slice(&table_bytes)?;
    let request: Request = read_json(&directory.join("circuit_input.json"))?;
    if request.table != table {
        return Err("the native request differs from the trusted lookup table".into());
    }
    validate(&table, &request.pairs)?;
    validate_gelu_table(&table, &request.settings)?;
    let count = request.pairs.len();
    let pairs = override_pairs.unwrap_or(request.pairs);
    if pairs.len() != count {
        return Err("the native public position count does not match".into());
    }
    let srs = load_parameters(&param_bytes, table.len())?;
    let model_enc = arr1(&public_data(&table, &srs))
        .into_dyn()
        .map(|data| DataEnc::new(&srs, data));
    let mut rounds = Vec::new();
    for (index, round) in saved.rounds.iter().enumerate() {
        if round.round != index + 1 || round.proof != format!("proof-{:03}.bin", round.sequence) {
            return Err("the saved native round list has invalid ordering or proof names".into());
        }
        let result = (|| -> Result<f64, Box<dyn Error>> {
            let bytes = fs::read(directory.join(&round.proof))?;
            if bytes.len() != round.proof_size || digest(&bytes) != round.proof_sha256 {
                return Err("the saved native proof fingerprint does not match".into());
            }
            let time = Instant::now();
            verify_proofs(&srs, &table, &pairs, &model_enc, &bytes)?;
            Ok(time.elapsed().as_secs_f64())
        })();
        rounds.push(match result {
            Ok(seconds) => json!({"round":round.round,"proof":round.proof,"verification_time":seconds,"verified":true}),
            Err(error) => json!({"round":round.round,"proof":round.proof,"reason":error.to_string(),"verified":false}),
        });
    }
    send(
        json!({"schema_version":1,"framework":"zktorch","k":null,"params_sha256":trusted.params_sha256,
        "verification_key_sha256":trusted.verification_key_sha256,"passed":rounds.iter().all(|r|r["verified"]==true),"rounds":rounds}),
    )?;
    Ok(())
}

fn verify_proofs(
    srs: &SRS,
    table: &[Pair],
    pairs: &[Pair],
    model: &ArrayD<DataEnc>,
    mut bytes: &[u8],
) -> Result<(), Box<dyn Error>> {
    let proofs = Vec::<NativeProof>::deserialize_compressed(&mut bytes)?;
    if pairs.is_empty() || proofs.len() != pairs.len().div_ceil(table.len()) || !bytes.is_empty() {
        return Err("the native proof does not cover the supplied public positions".into());
    }
    let block = CQ2BasicBlock {
        n: table.len(),
        setup: None,
    };
    for (index, (chunk, proof)) in pairs.chunks(table.len()).zip(proofs).enumerate() {
        if (proof.0.len(), proof.1.len(), proof.2.len()) != (14, 2, 1) {
            return Err("invalid native CQ2 proof shape".into());
        }
        let mut padded = chunk.to_vec();
        padded.resize(table.len(), table[0]);
        let encoded =
            public_data(&padded, srs).map(|data| arr0(DataEnc::new(srs, &data)).into_dyn());
        let mut rng = transcript(model, &encoded, index, pairs.len())?;
        let checks = block.verify(
            srs,
            model,
            &encoded.iter().collect(),
            &vec![],
            (&proof.0, &proof.1, &proof.2),
            &mut rng,
            Arc::new(Mutex::new(HashMap::new())),
        );
        if !checks.into_iter().all(|check| {
            let (left, right): (Vec<_>, Vec<_>) = check.into_iter().unzip();
            Bn254::multi_pairing(left, right).is_zero()
        }) {
            return Err(
                format!("zkTorch rejected an invalid lookup proof in chunk {index}").into(),
            );
        }
    }
    Ok(())
}

fn validate(table: &[Pair], pairs: &[Pair]) -> Result<(), Box<dyn Error>> {
    if table.len() < 2
        || !table.len().is_power_of_two()
        || pairs.is_empty()
        || table
            .windows(2)
            .any(|rows| rows[0].input.checked_add(1) != Some(rows[1].input))
    {
        return Err("invalid native direct map table or public position count".into());
    }
    for pair in pairs {
        let index = usize::try_from(i128::from(pair.input) - i128::from(table[0].input))?;
        if table.get(index) != Some(pair) {
            return Err("a public pair is absent from the native direct map".into());
        }
    }
    Ok(())
}

fn validate_gelu_table(table: &[Pair], settings: &Settings) -> Result<(), Box<dyn Error>> {
    if settings.activation != "gelu"
        || !settings.input_scale.is_power_of_two()
        || !settings.output_scale.is_power_of_two()
    {
        return Err("native GELU requires power-of-two input and output scales".into());
    }
    let input_scale = settings.input_scale as f64;
    let output_scale = settings.output_scale as f64;
    if table.iter().any(|pair| {
        (zk_torch::util::gelu(pair.input as f64 / input_scale) * output_scale).round() as i64
            != pair.output
    }) {
        return Err(
            "the configured direct map differs from zkTorch GELU at an integer input".into(),
        );
    }
    Ok(())
}

fn public_data(pairs: &[Pair], srs: &SRS) -> [Data; 2] {
    [
        pairs
            .iter()
            .map(|pair| Fr::from(pair.input))
            .collect::<Vec<_>>(),
        pairs.iter().map(|pair| Fr::from(pair.output)).collect(),
    ]
    .map(|column| {
        let mut data = Data::new(srs, &column);
        data.r = Fr::zero();
        data
    })
}

fn transcript(
    model: &ArrayD<DataEnc>,
    encoded: &[ArrayD<DataEnc>; 2],
    chunk: usize,
    count: usize,
) -> Result<StdRng, Box<dyn Error>> {
    let mut hash = Keccak256::new();
    hash.update(b"thesis-zktorch-public-cq2-v1");
    hash.update((chunk as u64).to_le_bytes());
    hash.update((count as u64).to_le_bytes());
    for item in model
        .iter()
        .chain(encoded.iter().flat_map(|col| col.iter()))
    {
        let mut bytes = Vec::new();
        item.g1.serialize_compressed(&mut bytes)?;
        hash.update(bytes);
    }
    Ok(StdRng::from_seed(hash.finalize().into()))
}

fn read_json<T: for<'a> Deserialize<'a>>(path: &Path) -> Result<T, Box<dyn Error>> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn send(value: Value) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{value}")?;
    stdout.flush()
}
