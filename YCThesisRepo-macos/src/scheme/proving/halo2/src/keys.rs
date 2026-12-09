use std::{
    error::Error,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, Write},
    path::Path,
};

use halo2_proofs::{
    halo2curves::{
        bn256::{Bn256, Fr, G1Affine},
        ff::PrimeField,
    },
    plonk::{keygen_pk, keygen_vk, Circuit, ProvingKey, VerifyingKey},
    poly::{commitment::Params, kzg::commitment::ParamsKZG},
    SerdeFormat,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const BACKEND: &str = "halo2-pse-0.3.0-bn254-kzg-shplonk";
const PARAM_FORMAT: SerdeFormat = SerdeFormat::RawBytes;
const VK_FORMAT: SerdeFormat = SerdeFormat::Processed;
const PK_FORMAT: SerdeFormat = SerdeFormat::RawBytes;

pub struct Parameters {
    pub params: ParamsKZG<Bn256>,
    pub sha256: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyManifest {
    schema_version: u32,
    backend: String,
    circuit: String,
    pub k: u32,
    pub params_sha256: String,
    pub verification_key_sha256: String,
    pub proving_key_sha256: String,
}

impl KeyManifest {
    pub fn check_backend(&self, name: &str, k: u32) -> Result<(), &'static str> {
        if self.schema_version != 1
            || self.backend != BACKEND
            || self.circuit != name
            || self.k != k
        {
            return Err("the trusted key manifest has the wrong backend, circuit or k");
        }
        Ok(())
    }
}

pub struct Keys {
    pub proving: ProvingKey<G1Affine>,
    pub manifest: KeyManifest,
    pub reused: bool,
}

pub fn load_parameters(
    path: &Path,
    expected_k: u32,
    expected_sha256: &str,
) -> Result<Parameters, Box<dyn Error>> {
    if expected_k > Fr::S {
        return Err("the recorded k exceeds the Halo2 scalar field capacity".into());
    }
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = [0; 4];
    reader.read_exact(&mut header)?;
    let found_k = u32::from_le_bytes(header);
    if found_k != expected_k {
        return Err(format!("the parameter file uses k={found_k}, expected k={expected_k}").into());
    }
    reader.rewind()?;
    let sha256 = digest(&mut reader)?;
    if sha256 != expected_sha256 {
        return Err("the parameter file fingerprint does not match".into());
    }
    reader.rewind()?;
    let params = ParamsKZG::<Bn256>::read_custom(&mut reader, PARAM_FORMAT)?;
    require_end(&mut reader)?;
    Ok(Parameters { params, sha256 })
}

pub fn write_parameters(path: &Path, params: &ParamsKZG<Bn256>) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create_new(path)?);
    params.write_custom(&mut writer, PARAM_FORMAT)?;
    writer.flush()
}

pub fn load_or_create_keys<C: Circuit<Fr>>(
    circuit: &C,
    name: &str,
    params: &Parameters,
    directory: &Path,
) -> Result<Keys, Box<dyn Error>> {
    match directory.symlink_metadata() {
        Ok(_) => load_keys(circuit, name, params, directory),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            create_keys(circuit, name, params, directory)
        }
        Err(error) => Err(error.into()),
    }
}

fn load_keys<C: Circuit<Fr>>(
    circuit: &C,
    name: &str,
    params: &Parameters,
    directory: &Path,
) -> Result<Keys, Box<dyn Error>> {
    let manifest: KeyManifest = read_json(&directory.join("manifest.json"))?;
    if manifest.schema_version != 1
        || manifest.backend != BACKEND
        || manifest.circuit != name
        || manifest.k != params.params.k()
        || manifest.params_sha256 != params.sha256
    {
        return Err("the saved keys belong to a different circuit type or parameter file".into());
    }
    let vk = load_verification_key(
        circuit,
        params,
        &directory.join("verification_key.bin"),
        &manifest.verification_key_sha256,
    )?;
    let mut reader = BufReader::new(File::open(directory.join("proving_key.bin"))?);
    if digest(&mut reader)? != manifest.proving_key_sha256 {
        return Err("the proving key fingerprint does not match".into());
    }
    reader.rewind()?;
    let proving = ProvingKey::<G1Affine>::read::<_, C>(&mut reader, PK_FORMAT, circuit.params())?;
    require_end(&mut reader)?;
    if proving.get_vk().to_bytes(VK_FORMAT) != vk.to_bytes(VK_FORMAT) {
        return Err("the proving key contains a different verification key".into());
    }
    Ok(Keys {
        proving,
        manifest,
        reused: true,
    })
}

fn create_keys<C: Circuit<Fr>>(
    circuit: &C,
    name: &str,
    params: &Parameters,
    directory: &Path,
) -> Result<Keys, Box<dyn Error>> {
    let parent = directory
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let staged = staging.path().join("keys");
    fs::create_dir(&staged)?;
    let empty = circuit.without_witnesses();
    let vk = keygen_vk(&params.params, &empty)?;
    let proving = keygen_pk(&params.params, vk, &empty)?;
    let vk_path = staged.join("verification_key.bin");
    write_verification_key(&vk_path, proving.get_vk())?;
    let pk_path = staged.join("proving_key.bin");
    let mut writer = BufWriter::new(File::create_new(&pk_path)?);
    proving.write(&mut writer, PK_FORMAT)?;
    writer.flush()?;
    let manifest = KeyManifest {
        schema_version: 1,
        backend: BACKEND.into(),
        circuit: name.into(),
        k: params.params.k(),
        params_sha256: params.sha256.clone(),
        verification_key_sha256: file_sha256(&vk_path)?,
        proving_key_sha256: file_sha256(&pk_path)?,
    };
    write_json(&staged.join("manifest.json"), &manifest)?;
    if directory.symlink_metadata().is_ok() {
        return load_keys(circuit, name, params, directory);
    }
    match fs::rename(&staged, directory) {
        Ok(()) => Ok(Keys {
            proving,
            manifest,
            reused: false,
        }),
        Err(_) if directory.symlink_metadata().is_ok() => {
            load_keys(circuit, name, params, directory)
        }
        Err(error) => Err(error.into()),
    }
}

pub fn load_verification_key<C: Circuit<Fr>>(
    circuit: &C,
    params: &Parameters,
    path: &Path,
    expected_sha256: &str,
) -> Result<VerifyingKey<G1Affine>, Box<dyn Error>> {
    let bytes = read_verified(path, expected_sha256)?;
    let expected = keygen_vk(&params.params, &circuit.without_witnesses())?;
    if expected.to_bytes(VK_FORMAT) != bytes {
        return Err(
            "the saved verification key differs from the current fixed tables or wiring".into(),
        );
    }
    Ok(expected)
}

pub fn read_trusted_verification_key<C: Circuit<Fr>>(
    path: &Path,
    manifest: &KeyManifest,
    circuit_params: C::Params,
) -> Result<VerifyingKey<G1Affine>, Box<dyn Error>> {
    let bytes = read_verified(path, &manifest.verification_key_sha256)?;
    let mut reader = bytes.as_slice();
    let key = VerifyingKey::<G1Affine>::read::<_, C>(&mut reader, VK_FORMAT, circuit_params)?;
    require_end(&mut reader)?;
    if key.get_domain().k() != manifest.k {
        return Err("the verification key has the wrong k".into());
    }
    Ok(key)
}

pub fn write_verification_key(path: &Path, key: &VerifyingKey<G1Affine>) -> io::Result<()> {
    key.write(&mut File::create_new(path)?, VK_FORMAT)
}

pub fn read_verified(path: &Path, expected_sha256: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes_sha256(&bytes) != expected_sha256 {
        return Err(format!("the file fingerprint does not match: {}", path.display()).into());
    }
    Ok(bytes)
}

pub fn bytes_sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn file_sha256(path: &Path) -> io::Result<String> {
    digest(&mut BufReader::new(File::open(path)?))
}

fn digest(reader: &mut impl Read) -> io::Result<String> {
    let mut sha = Sha256::new();
    io::copy(reader, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

fn require_end(reader: &mut impl Read) -> io::Result<()> {
    if reader.read(&mut [0; 1])? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected data after the Halo2 artifact",
        ));
    }
    Ok(())
}

pub fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, Box<dyn Error>> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

pub fn write_json(path: &Path, data: &impl Serialize) -> Result<(), Box<dyn Error>> {
    let mut file = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer(&mut file, data)?;
    file.flush()?;
    Ok(())
}
