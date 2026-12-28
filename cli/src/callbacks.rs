//! Callbacks through the Rust API, one check to a process, for the integration suite:
//! `highs-rs-callbacks MODELS rust.simplex-interrupt`, or another case of `main`.
//! MODELS holds small.mps, transport.mps, split.mps and split.sol (the objective of a solution, then its
//! values). MT_INTEGRATION_THREADS is the number of threads. Prints `PASS CASE key=value ...` as the last
//! line and exits 0 if every assertion held, `UNSUPPORTED` and 3 if this API can't make one of them.

use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_status::HighsStatus;

type Check = Result<String, String>;

const NO_GETTER: &str = "a callback cannot call get_num_col: run borrows the Highs mutably until it returns";

fn ensure(holds: bool, what: impl Into<String>) -> Result<(), String> {
    if holds { Ok(()) } else { Err(what.into()) }
}

fn load(models: &str, model: &str, options: &[(&str, &str)]) -> Result<Highs, String> {
    let mut highs = Highs::new();
    set_threads(&mut highs)?;
    for (option, value) in [("output_flag", "false")].iter().chain(options) {
        ensure(highs.set_option_value(option, *value) == HighsStatus::kOk, format!("option {option} refused"))?;
    }
    ensure(highs.read_model(&format!("{models}/{model}")) == HighsStatus::kOk, format!("cannot read {model}"))?;
    Ok(highs)
}

fn set_threads(highs: &mut Highs) -> Result<(), String> {
    let Ok(threads) = std::env::var("MT_INTEGRATION_THREADS") else { return Ok(()) };
    ensure(highs.set_option_value("threads", threads.as_str()) == HighsStatus::kOk, format!("threads {threads} refused"))
}

fn start(highs: &mut Highs, callback: i32) -> Result<(), String> {
    ensure(highs.start_callback(callback) == HighsStatus::kOk, format!("callback {callback} refused"))
}

fn simplex_interrupt(models: &str) -> Check {
    let mut highs = load(models, "small.mps", &[("solver", "simplex"), ("presolve", "off"), ("simplex_callback_frequency", "1")])?;
    let calls = Arc::new(AtomicI32::new(0));
    let count = calls.clone();
    highs.set_callback(move |_, _, _, input| {
        count.fetch_add(1, Relaxed);
        input.user_interrupt = true;
    });
    start(&mut highs, kCallbackSimplexInterrupt)?;
    highs.run();
    let (calls, iterations, status) =
        (calls.load(Relaxed), highs.get_info().simplex_iteration_count, *highs.get_model_status());
    ensure(calls > 0, "the callback never ran")?;
    ensure(status == HighsModelStatus::kInterrupt, format!("status {status:?}"))?;
    Ok(format!("calls={calls} iterations={iterations} status={status:?}"))
}

/// The case wants a getter called inside the callback, which this API can't do. The rest is checked.
fn logging_callback(models: &str) -> Check {
    let mut highs = load(models, "small.mps", &[("presolve", "off"), ("output_flag", "true"), ("log_to_console", "false")])?;
    let calls = Arc::new(AtomicI32::new(0));
    let count = calls.clone();
    highs.set_callback(move |kind, message, _, _| {
        if kind == kCallbackLogging && !message.is_empty() {
            count.fetch_add(1, Relaxed);
        }
    });
    start(&mut highs, kCallbackLogging)?;
    highs.run();
    let (calls, status, objective) =
        (calls.load(Relaxed), *highs.get_model_status(), highs.get_info().objective_function_value);
    ensure(calls > 0, "no message during the solve")?;
    ensure(status == HighsModelStatus::kOptimal, format!("status {status:?}"))?;
    ensure((objective - 65.0).abs() <= 1e-6, format!("objective {objective}"))?;
    Ok(format!("{NO_GETTER}; messages={calls} status={status:?} objective={objective}"))
}

/// HiGHS has the solution that the callback offers by the first interrupt check after it.
fn mip_user_solution(models: &str) -> Check {
    let text = std::fs::read_to_string(format!("{models}/split.sol")).map_err(|e| e.to_string())?;
    let values: Vec<f64> =
        text.split_whitespace().map(str::parse).collect::<Result<_, _>>().map_err(|e| format!("split.sol: {e}"))?;
    let (&objective, x) = values.split_first().ok_or("split.sol is empty")?;
    // Without these HiGHS could find a solution of its own first
    let options = [("presolve", "off"), ("mip_heuristic_run_feasibility_jump", "false"), ("mip_heuristic_effort", "0")];
    let mut highs = load(models, "split.mps", &options)?;
    ensure(x.len() as i64 == highs.get_num_col() as i64, "split.sol has another number of columns")?;
    let seen = Arc::new(Mutex::new((None, None))); // the status of the offer, and the primal bound afterwards
    let (note, offered) = (seen.clone(), x.to_vec());
    highs.set_callback(move |kind, _, out, input| {
        let mut seen = note.lock().unwrap();
        if kind == kCallbackMipUserSolution && seen.0.is_none() {
            seen.0 = Some(input.set_solution(offered.len() as _, &offered));
        } else if kind == kCallbackMipInterrupt && seen.0.is_some() && seen.1.is_none() {
            seen.1 = Some(out.mip_primal_bound);
            input.user_interrupt = true;
        }
    });
    start(&mut highs, kCallbackMipUserSolution)?;
    start(&mut highs, kCallbackMipInterrupt)?;
    highs.run();
    let (offer, bound) = *seen.lock().unwrap();
    let status = *highs.get_model_status();
    ensure(offer == Some(HighsStatus::kOk), format!("the offer returned {offer:?}"))?;
    let bound = bound.ok_or("no interrupt check after the offer")?;
    ensure(status == HighsModelStatus::kInterrupt, format!("status {status:?}"))?;
    ensure((bound - objective).abs() <= 1e-6, format!("primal bound {bound}, offered {objective}"))?;
    let (incumbent, value) = (&highs.get_solution().col_value, highs.get_info().objective_function_value);
    ensure((value - objective).abs() <= 1e-6, format!("objective {value}, offered {objective}"))?;
    ensure(
        incumbent.len() == x.len() && incumbent.iter().zip(x).all(|(a, b)| (a - b).abs() <= 1e-6),
        "the incumbent is not the solution offered",
    )?;
    Ok(format!("offered={objective} objective={value} columns_equal={} status={status:?}", x.len()))
}

/// The least of three times without a callback and with one at every iteration.
fn simplex_overhead(models: &str) -> Check {
    let options = [("presolve", "off"), ("solver", "simplex"), ("simplex_callback_frequency", "1")];
    let mut least = [f64::INFINITY; 2];
    let (mut calls, mut objectives) = (0, Vec::new());
    for _ in 0..3 {
        for with in [false, true] {
            let mut highs = load(models, "transport.mps", &options)?;
            let count = Arc::new(AtomicI32::new(0));
            if with {
                let count = count.clone();
                highs.set_callback(move |_, _, _, _| {
                    count.fetch_add(1, Relaxed);
                });
                start(&mut highs, kCallbackSimplexInterrupt)?;
            }
            let began = Instant::now();
            highs.run();
            least[with as usize] = least[with as usize].min(began.elapsed().as_secs_f64());
            let status = *highs.get_model_status();
            ensure(status == HighsModelStatus::kOptimal, format!("status {status:?}"))?;
            objectives.push(highs.get_info().objective_function_value);
            calls = count.load(Relaxed);
        }
    }
    let (first, ratio) = (objectives[0], least[1] / least[0]);
    ensure(calls > 0, "the callback never ran")?;
    ensure(objectives.iter().all(|o| (o - 12000.0).abs() <= 1e-6), format!("objectives {objectives:?}"))?;
    let line = format!("without={:.4} with={:.4} calls={calls} ratio={ratio:.3} objective={first}", least[0], least[1]);
    ensure(ratio <= 1.5, line.clone())?;
    Ok(line)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let checks: [(&str, fn(&str) -> Check); 4] = [
        ("rust.simplex-interrupt", simplex_interrupt),
        ("rust.logging-callback", logging_callback),
        ("rust.mip-user-solution", mip_user_solution),
        ("rust.simplex-overhead", simplex_overhead),
    ];
    let [models, name] = &args[..] else {
        eprintln!("usage: highs-rs-callbacks MODELS CASE");
        std::process::exit(2);
    };
    let Some((_, check)) = checks.iter().find(|(known, _)| known == name) else {
        eprintln!("unknown case {name}");
        std::process::exit(2);
    };
    match check(models) {
        Ok(line) if line.starts_with(NO_GETTER) => {
            println!("UNSUPPORTED {name} {line}");
            std::process::exit(3);
        }
        Ok(line) => println!("PASS {name} {line}"),
        Err(why) => {
            println!("FAIL {name} {why}");
            std::process::exit(1);
        }
    }
}
