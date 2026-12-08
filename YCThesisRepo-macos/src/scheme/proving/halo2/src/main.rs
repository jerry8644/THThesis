use std::{io, process::ExitCode};

use serde::Deserialize;
use thesis_halo2::circuits::hermite::{Cell, HermiteCircuit, Settings};

#[derive(Deserialize)]
struct Request {
    settings: Settings,
    cells: Vec<Cell>,
    input_int: i64,
    output: i64,
    remainder: i128,
    layout_used_rows: usize,
    k: u32,
}

fn check() -> Result<(), Box<dyn std::error::Error>> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let circuit = HermiteCircuit::new(
        request.settings,
        request.cells,
        request.input_int,
        request.output,
        request.remainder,
    )?;
    let result = circuit.check(request.k, request.layout_used_rows)?;
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}

fn main() -> ExitCode {
    match check() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
