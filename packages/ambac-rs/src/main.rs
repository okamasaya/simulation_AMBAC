//! ambac-rec: summarise a phyphox CSV export (M0). Recording from a live
//! sensor stream and replay into the ambac core come in later milestones.

use std::fs::File;
use std::io::BufReader;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--version") => {
            println!("ambac-rec {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some(path) => match File::open(path) {
            Ok(f) => match ambac_rs::phyphox::read(BufReader::new(f)) {
                Ok(s) => {
                    println!("columns: {}", s.columns.join(" | "));
                    println!("rows: {}", s.t.len());
                    if let Some(dt) = s.mean_dt() {
                        println!("mean dt: {:.6} s ({:.1} Hz)", dt, 1.0 / dt);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{path}: {e}");
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("{path}: {e}");
                ExitCode::FAILURE
            }
        },
        None => {
            eprintln!("usage: ambac-rec <phyphox.csv> | --version");
            ExitCode::from(2)
        }
    }
}
