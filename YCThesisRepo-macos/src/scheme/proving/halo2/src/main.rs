use std::{io, process::ExitCode};

use serde::Deserialize;
use thesis_halo2::circuits::conversion::{ConversionBatch, ConversionCircuit};
use thesis_halo2::circuits::hermite::{Cell, HermiteCircuit, Settings};
use thesis_halo2::circuits::public_io::{PublicLayout, PublicPair};

#[derive(Deserialize)]
struct PublicRequest {
    layout: PublicLayout,
    pairs: Vec<PublicPair>,
}

#[derive(Deserialize)]
struct Request {
    settings: Settings,
    cells: Vec<Cell>,
    input_int: Option<i64>,
    output: Option<i64>,
    remainder: Option<i128>,
    conversion_batch: Option<ConversionBatch>,
    public_io: Option<PublicRequest>,
    layout_used_rows: usize,
}

fn check() -> Result<(), Box<dyn std::error::Error>> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    if let Some(batch) = request.conversion_batch {
        let circuit = ConversionCircuit::new(request.settings, request.cells, batch)?;
        let result = match request.public_io {
            Some(public) => circuit
                .with_public_io(public.layout)?
                .check_public_io(request.layout_used_rows, &public.pairs)?,
            None => circuit.check(request.layout_used_rows)?,
        };
        serde_json::to_writer(io::stdout().lock(), &result)?;
        return Ok(());
    }
    if request.public_io.is_some() {
        return Err("the original public positions require a conversion batch".into());
    }
    let circuit = HermiteCircuit::new(
        request.settings,
        request.cells,
        request
            .input_int
            .ok_or("a representative input is required")?,
        request
            .output
            .ok_or("a representative output is required")?,
        request
            .remainder
            .ok_or("a representative remainder is required")?,
    )?;
    let result = circuit.check(request.layout_used_rows)?;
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
