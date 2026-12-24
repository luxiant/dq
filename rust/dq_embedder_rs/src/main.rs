//! `dq-embedder-rs` CLI: 외부 크레이트 0개 순수 `std` GGUF v3 수치 패리티 검증 및 CPU 성능·메모리 벤치마크.

#![deny(unsafe_code)]

pub mod gguf;
pub mod json_lite;
pub mod kquant;
pub mod model;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process;
use std::thread;
use std::time::Instant;

use gguf::GgufFile;
use json_lite::{parse_json, to_json_pretty, JsonValue};
use model::{DqGteModel, SequenceInput};

#[derive(Debug)]
struct CliArgs {
    gguf_path: PathBuf,
    golden_path: Option<PathBuf>,
    threads: usize,
    bench_iters: usize,
    report_out: Option<PathBuf>,
}

fn parse_cli_args(raw_args: &[String]) -> Result<CliArgs, String> {
    let default_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut gguf_path: Option<PathBuf> = None;
    let mut golden_path: Option<PathBuf> = None;
    let mut threads: usize = default_threads;
    let mut bench_iters: usize = 5;
    let mut report_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--gguf" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "Missing value after --gguf".to_string())?;
                gguf_path = Some(PathBuf::from(val));
            }
            "--golden" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "Missing value after --golden".to_string())?;
                golden_path = Some(PathBuf::from(val));
            }
            "--threads" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "Missing value after --threads".to_string())?;
                threads = val
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid --threads {val:?}: {e}"))?;
                if threads == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
            }
            "--bench-iters" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "Missing value after --bench-iters".to_string())?;
                bench_iters = val
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid --bench-iters {val:?}: {e}"))?;
            }
            "--report-out" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "Missing value after --report-out".to_string())?;
                report_out = Some(PathBuf::from(val));
            }
            "--help" | "-h" => {
                return Err(
                    "Usage: dq-embedder-rs --gguf <path> [--golden <path>] [--threads N] [--bench-iters N] [--report-out <path>]".to_string()
                );
            }
            unknown => {
                return Err(format!("Unknown CLI argument: {unknown:?}"));
            }
        }
        i += 1;
    }

    let gguf_path = gguf_path.ok_or_else(|| "Required argument --gguf <path> is missing".to_string())?;
    Ok(CliArgs {
        gguf_path,
        golden_path,
        threads,
        bench_iters,
        report_out,
    })
}

fn read_linux_proc_memory_mib() -> (f64, f64) {
    let Ok(status_txt) = fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0);
    };
    let mut vm_rss_kb = 0.0_f64;
    let mut vm_hwm_kb = 0.0_f64;
    for line in status_txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(v) = tok.parse::<f64>() {
                    vm_rss_kb = v;
                }
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(v) = tok.parse::<f64>() {
                    vm_hwm_kb = v;
                }
            }
        }
    }
    (vm_rss_kb / 1024.0, vm_hwm_kb / 1024.0)
}

fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut max_err = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let diff = (xf - yf).abs();
        if diff > max_err {
            max_err = diff;
        }
    }
    let cos = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
    };
    (cos, max_err)
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

fn max_abs_slice_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .fold(0.0_f64, f64::max)
}

fn percentile_sorted(sorted_ms: &[f64], p: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ms.len() as f64 - 1.0) * p).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

fn run_parity_verification(
    model: &DqGteModel,
    golden_path: &Path,
    num_threads: usize,
) -> Result<JsonValue, String> {
    let raw_txt = fs::read_to_string(golden_path)
        .map_err(|e| format!("Failed to read golden JSON {}: {e}", golden_path.display()))?;
    let root = parse_json(&raw_txt)?;
    let samples_json = root.require("samples")?.as_array()?;
    if samples_json.is_empty() {
        return Err("Golden parity JSON contains zero samples".to_string());
    }

    let mut min_cos = 1.0_f64;
    let mut sum_cos = 0.0_f64;
    let mut global_max_abs = 0.0_f64;

    let mut rust_embs: Vec<Vec<f32>> = Vec::with_capacity(samples_json.len());
    let mut ref_embs: Vec<Vec<f32>> = Vec::with_capacity(samples_json.len());
    let mut lang_first_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_sample_entries: Vec<JsonValue> = Vec::with_capacity(samples_json.len());

    let mut emb_debug_max_err = 0.0_f64;
    let mut layer0_debug_max_err = 0.0_f64;
    let mut rust_layer0_checksum = 0.0_f64;
    let mut ref_layer0_checksum = 0.0_f64;

    for (idx, item) in samples_json.iter().enumerate() {
        let sample_id = item.require("id")?.as_str()?.to_string();
        let lang = item.require("lang")?.as_str()?.to_string();
        let input_ids = item.require("input_ids")?.to_u32_vec()?;
        let attention_mask = item.require("attention_mask")?.to_u8_vec()?;
        let token_type_vec = match item.get("token_type_ids") {
            Some(JsonValue::Null) | None => None,
            Some(v) => Some(v.to_u32_vec()?),
        };
        let expected_emb = item.require("expected_embedding")?.to_f32_vec()?;
        if expected_emb.len() != model.config.hidden_size {
            return Err(format!(
                "Sample {sample_id} expected_embedding dim {} != model hidden_size {}",
                expected_emb.len(),
                model.config.hidden_size
            ));
        }

        let seq_in = SequenceInput {
            input_ids: &input_ids,
            attention_mask: &attention_mask,
            token_type_ids: token_type_vec.as_deref(),
        };
        let (rust_emb, debug_trace) =
            model.encode_single_with_debug(&seq_in, num_threads, idx == 0)?;

        if idx == 0 {
            if let (Some(dbg_obj), Some(trace)) = (root.get("debug_first_sample"), debug_trace) {
                let ref_emb8 = dbg_obj
                    .require("embedding_output_cls_first8")?
                    .to_f32_vec()?;
                let ref_l0_8 = dbg_obj
                    .require("layer0_output_cls_first8")?
                    .to_f32_vec()?;
                emb_debug_max_err =
                    max_abs_slice_diff(&trace.embedding_output_cls_first8, &ref_emb8);
                layer0_debug_max_err =
                    max_abs_slice_diff(&trace.layer0_output_cls_first8, &ref_l0_8);
                rust_layer0_checksum = trace
                    .layer0_output_cls_first8
                    .iter()
                    .map(|&v| v as f64)
                    .sum();
                ref_layer0_checksum = ref_l0_8.iter().map(|&v| v as f64).sum();
            }
        }

        let (cos, max_err) = cosine_and_max_abs(&expected_emb, &rust_emb);
        if cos < min_cos {
            min_cos = cos;
        }
        sum_cos += cos;
        if max_err > global_max_abs {
            global_max_abs = max_err;
        }

        lang_first_idx.entry(lang.clone()).or_insert(idx);
        rust_embs.push(rust_emb);
        ref_embs.push(expected_emb);

        per_sample_entries.push(JsonValue::Object(vec![
            ("id".to_string(), JsonValue::Str(sample_id)),
            ("lang".to_string(), JsonValue::Str(lang)),
            ("seq_len".to_string(), JsonValue::Number(input_ids.len() as f64)),
            ("cosine_similarity".to_string(), JsonValue::Number(cos)),
            ("max_abs_error".to_string(), JsonValue::Number(max_err)),
        ]));
    }

    let n = rust_embs.len();
    let mean_cos = sum_cos / (n as f64);

    let mut all_pair_max_err = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let s_rust = dot_f32(&rust_embs[i], &rust_embs[j]);
            let s_ref = dot_f32(&ref_embs[i], &ref_embs[j]);
            let diff = (s_rust - s_ref).abs();
            if diff > all_pair_max_err {
                all_pair_max_err = diff;
            }
        }
    }

    let lang_indices: Vec<usize> = lang_first_idx.values().copied().collect();
    let mut lang_matrix_max_err = 0.0_f64;
    for &i in &lang_indices {
        for &j in &lang_indices {
            let s_rust = dot_f32(&rust_embs[i], &rust_embs[j]);
            let s_ref = dot_f32(&ref_embs[i], &ref_embs[j]);
            let diff = (s_rust - s_ref).abs();
            if diff > lang_matrix_max_err {
                lang_matrix_max_err = diff;
            }
        }
    }

    Ok(JsonValue::Object(vec![
        ("num_samples".to_string(), JsonValue::Number(n as f64)),
        (
            "num_unique_languages".to_string(),
            JsonValue::Number(lang_first_idx.len() as f64),
        ),
        (
            "min_cosine_similarity".to_string(),
            JsonValue::Number(min_cos),
        ),
        (
            "mean_cosine_similarity".to_string(),
            JsonValue::Number(mean_cos),
        ),
        (
            "max_abs_error".to_string(),
            JsonValue::Number(global_max_abs),
        ),
        (
            "sample_pairwise_similarity_max_abs_error".to_string(),
            JsonValue::Number(all_pair_max_err),
        ),
        (
            "language_pairwise_similarity_max_abs_error".to_string(),
            JsonValue::Number(lang_matrix_max_err),
        ),
        (
            "debug_first_sample".to_string(),
            JsonValue::Object(vec![
                (
                    "embedding_first8_max_abs_error".to_string(),
                    JsonValue::Number(emb_debug_max_err),
                ),
                (
                    "layer0_first8_max_abs_error".to_string(),
                    JsonValue::Number(layer0_debug_max_err),
                ),
                (
                    "rust_layer0_first8_sum".to_string(),
                    JsonValue::Number(rust_layer0_checksum),
                ),
                (
                    "pytorch_layer0_first8_sum".to_string(),
                    JsonValue::Number(ref_layer0_checksum),
                ),
            ]),
        ),
        ("per_sample".to_string(), JsonValue::Array(per_sample_entries)),
    ]))
}

fn build_synthetic_batch(
    vocab_size: usize,
    batch_size: usize,
    seq_len: usize,
) -> (Vec<Vec<u32>>, Vec<Vec<u8>>) {
    let mut ids_batch = Vec::with_capacity(batch_size);
    let mut mask_batch = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let mut ids = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let tok = ((b * 131 + t * 17 + 3) % vocab_size.max(1)) as u32;
            ids.push(tok);
        }
        ids_batch.push(ids);
        mask_batch.push(vec![1_u8; seq_len]);
    }
    (ids_batch, mask_batch)
}

fn run_cpu_benchmarks(
    model: &DqGteModel,
    num_threads: usize,
    bench_iters: usize,
) -> Result<Vec<JsonValue>, String> {
    if bench_iters == 0 {
        return Ok(Vec::new());
    }
    let max_pos = model.config.max_position_embeddings.max(1);
    let configs: &[(usize, usize)] = &[
        (1, 32.min(max_pos)),
        (1, 128.min(max_pos)),
        (1, 256.min(max_pos)),
        (8, 128.min(max_pos)),
        (32, 128.min(max_pos)),
    ];

    let mut entries = Vec::with_capacity(configs.len());
    for &(batch_size, seq_len) in configs {
        let (ids_vecs, mask_vecs) =
            build_synthetic_batch(model.config.vocab_size, batch_size, seq_len);
        let inputs: Vec<SequenceInput<'_>> = (0..batch_size)
            .map(|b| SequenceInput {
                input_ids: &ids_vecs[b],
                attention_mask: &mask_vecs[b],
                token_type_ids: None,
            })
            .collect();

        // 1 warmup iteration
        let _ = model.encode_batch(&inputs, num_threads)?;

        let mut latencies_ms = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t0 = Instant::now();
            let out = model.encode_batch(&inputs, num_threads)?;
            std::hint::black_box(&out);
            latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean_ms = latencies_ms.iter().sum::<f64>() / (latencies_ms.len() as f64);
        let p50_ms = percentile_sorted(&latencies_ms, 0.50);
        let p95_ms = percentile_sorted(&latencies_ms, 0.95);
        let docs_per_sec = if mean_ms > 0.0 {
            (batch_size as f64) / (mean_ms / 1000.0)
        } else {
            0.0
        };

        entries.push(JsonValue::Object(vec![
            ("batch_size".to_string(), JsonValue::Number(batch_size as f64)),
            ("seq_len".to_string(), JsonValue::Number(seq_len as f64)),
            ("iterations".to_string(), JsonValue::Number(bench_iters as f64)),
            ("mean_ms".to_string(), JsonValue::Number(mean_ms)),
            ("p50_ms".to_string(), JsonValue::Number(p50_ms)),
            ("p95_ms".to_string(), JsonValue::Number(p95_ms)),
            ("docs_per_sec".to_string(), JsonValue::Number(docs_per_sec)),
        ]));
    }
    Ok(entries)
}

fn write_text_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create report directory {}: {e}", parent.display()))?;
        }
    }
    let tmp_path = path.with_extension(format!("tmp.{}", process::id()));
    let mut file = fs::File::create(&tmp_path)
        .map_err(|e| format!("Failed to create temp report {}: {e}", tmp_path.display()))?;
    file.write_all(content.as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("Failed writing temp report {}: {e}", tmp_path.display())
        })?;
    drop(file);
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("Atomic rename to {} failed: {e}", path.display())
    })
}

fn run() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let args = parse_cli_args(&raw_args)?;

    let t_load = Instant::now();
    let gguf = GgufFile::open(&args.gguf_path)?;
    let gguf_size_bytes = gguf.file_size_bytes();
    let gguf_size_mib = (gguf_size_bytes as f64) / (1024.0 * 1024.0);
    let model = DqGteModel::from_gguf(gguf)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let parity_json = match args.golden_path {
        Some(ref g_path) => run_parity_verification(&model, g_path, args.threads)?,
        None => JsonValue::Null,
    };

    let bench_entries = run_cpu_benchmarks(&model, args.threads, args.bench_iters)?;
    let (vm_rss_mib, vm_hwm_mib) = read_linux_proc_memory_mib();

    let report = JsonValue::Object(vec![
        (
            "engine".to_string(),
            JsonValue::Str("dq-embedder-rs (zero-crate pure std)".to_string()),
        ),
        (
            "gguf_path".to_string(),
            JsonValue::Str(args.gguf_path.display().to_string()),
        ),
        (
            "gguf_file_size_bytes".to_string(),
            JsonValue::Number(gguf_size_bytes as f64),
        ),
        (
            "gguf_file_size_mib".to_string(),
            JsonValue::Number(gguf_size_mib),
        ),
        ("load_time_ms".to_string(), JsonValue::Number(load_ms)),
        ("threads".to_string(), JsonValue::Number(args.threads as f64)),
        ("vm_rss_mib".to_string(), JsonValue::Number(vm_rss_mib)),
        ("vm_hwm_mib".to_string(), JsonValue::Number(vm_hwm_mib)),
        (
            "model_config".to_string(),
            JsonValue::Object(vec![
                (
                    "vocab_size".to_string(),
                    JsonValue::Number(model.config.vocab_size as f64),
                ),
                (
                    "hidden_size".to_string(),
                    JsonValue::Number(model.config.hidden_size as f64),
                ),
                (
                    "num_hidden_layers".to_string(),
                    JsonValue::Number(model.config.num_hidden_layers as f64),
                ),
                (
                    "num_attention_heads".to_string(),
                    JsonValue::Number(model.config.num_attention_heads as f64),
                ),
                (
                    "intermediate_size".to_string(),
                    JsonValue::Number(model.config.intermediate_size as f64),
                ),
            ]),
        ),
        ("parity".to_string(), parity_json),
        ("benchmarks".to_string(), JsonValue::Array(bench_entries)),
    ]);

    let rendered = to_json_pretty(&report);
    print!("{rendered}");
    if let Some(ref out_path) = args.report_out {
        write_text_atomic(out_path, &rendered)?;
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
