# NepVoice AI — Benchmark Harness

`bench.py` measures any model command against a manifest of test audio
and records the three numbers that decide model selection for the
production target (**2 vCPU / 8 GB RAM / no GPU, one phone call**):

- **WER** per category (`ne`, `en`, `mixed`, `phone`) and overall
- **Real-time factor** (RTF = processing wall time / audio duration)
- **Peak RSS** of the whole child process tree

No model is selected on size alone. Selection is by measured
WER + RTF + RAM on the simulated target. See `docs/OPTIMIZATION.md`
for the experiment matrix and acceptance gates.

Pure Python 3 standard library. `jiwer` is used for WER when installed;
otherwise a built-in word-level Levenshtein WER is used and the engine
is recorded in the results. Peak RSS is sampled from `/proc` on Linux
(no `psutil` needed).

## Quick start

```bash
python3 benchmarks/bench.py --help

# Per-utterance mode: the command contains {audio}; it runs once per
# manifest row and its stdout is taken as the hypothesis transcript.
python3 benchmarks/bench.py \
  --manifest data/test-manifest.jsonl \
  --label asr-student80m-int8-t2 \
  --cpus 2 --mem-limit-gb 8 \
  --out benchmarks/results/asr-student80m-int8-t2.json \
  -- python3 infer_asr.py --model models/student80m-int8.onnx {audio}

# Whole-manifest mode: the command runs once (e.g. a batch scorer or a
# server load test); hypotheses come from a file.
python3 benchmarks/bench.py \
  --manifest data/test-manifest.jsonl \
  --label brain-q4-kcq8 \
  --hypotheses runs/hyps.jsonl \
  --cpus 2 --mem-limit-gb 8 \
  --out benchmarks/results/brain-q4.json \
  -- ./run_brain_eval.sh
```

Exit code is 0 when every child run exited 0, 1 otherwise (results are
still written).

## Manifest format

JSON Lines, one object per line:

```json
{"id": "ne_001", "audio": "/path/a.wav", "category": "ne",
 "reference": "मेरो नाम राम हो", "duration_sec": 3.2}
```

- `audio`, `category` — required. Categories: `ne`, `en`, `mixed`,
  `phone` (phone = real or simulated 8 kHz telephone audio).
- `reference` — human-verified transcript, needed for WER. Test and
  validation references must never be machine-generated.
- `duration_sec` — optional; read from the WAV header when omitted.
  Rows with unknown duration are excluded from RTF and counted in
  `totals.unknown_duration`.
- `id` — optional; defaults to the audio file stem. Used to match
  hypotheses.

Hypotheses file (whole-manifest mode), JSON Lines:

```json
{"id": "ne_001", "hypothesis": "मेरो नाम राम हो"}
```

## Simulating the 2-core / 8 GB target

There is no production VPS yet, so the target is simulated on whatever
machine runs the benchmark:

- **CPU: `--cpus 2`** prefixes the command with
  `taskset -c 0,1` on Linux, pinning the whole process tree to two
  cores. Model thread settings (ONNX Runtime / llama.cpp) must *also*
  be set to the experiment's thread count — taskset caps the machine,
  the model flags decide how the model uses it. Record both.
- **Memory: `--mem-limit-gb 8`** is recorded in the results and peak
  RSS is checked against it (`totals.within_mem_limit`).
  `--enforce-mem-limit` additionally sets `RLIMIT_AS` in the child,
  but it is **off by default on purpose**: RLIMIT_AS caps *virtual*
  memory, and ONNX Runtime / llama.cpp reserve far more address space
  than they residently use, so a hard cap can kill a model that would
  fit comfortably in 8 GB RSS. Prefer the RSS check; use enforcement
  only for runtimes known to tolerate it. On a dedicated benchmark VM,
  a cgroup v2 `memory.max` limit is the most faithful hard cap.
- **Honesty rules:** a result measured without `--cpus 2` is a
  development number, not a target number, and must be labelled as
  such. Kaggle CPU numbers are indicative only. The binding numbers
  are re-measured under simulated limits, and again on the real VPS
  in Phase 8.

## Results

Every run writes one JSON file to `benchmarks/results/`, named after
its `--label`. Schema (version 1):

```json
{
  "schema_version": 1,
  "label": "asr-student80m-int8-t2",
  "timestamp_utc": "2026-…Z",
  "command": "the exact command line, shell-quoted",
  "mode": "per-file | whole-manifest",
  "environment": {
    "platform": "…", "host_cpus": 4, "pinned_cpus": 2,
    "mem_limit_gb": 8.0, "mem_limit_enforced": false,
    "note": "…"
  },
  "manifest": "path/to/manifest.jsonl",
  "totals": {
    "files": 0, "audio_sec": 0.0, "wall_sec": 0.0, "rtf": 0.0,
    "peak_rss_mb": 0.0, "within_mem_limit": true,
    "unknown_duration": 0, "wer": 0.0, "wer_engine": "jiwer"
  },
  "per_category": {
    "ne":    {"n": 0, "audio_sec": 0.0, "wall_sec": 0.0, "rtf": 0.0,
              "wer": 0.0, "wer_pairs": 0, "wer_engine": "jiwer"},
    "en":    {"…": "…"}, "mixed": {"…": "…"}, "phone": {"…": "…"}
  },
  "rows": [
    {"id": "…", "audio": "…", "category": "ne", "duration_sec": 0.0,
     "wall_sec": 0.0, "rtf": 0.0, "peak_rss_mb": 0.0,
     "returncode": 0, "reference": "…", "hypothesis": "…"}
  ]
}
```

Notes:

- In whole-manifest mode the per-row `wall_sec` / `rtf` /
  `peak_rss_mb` are `null` (only the totals are measured); in per-file
  mode the totals' wall time is the sum of the per-file runs.
- `wer_engine` is always recorded so a fallback-engine number is never
  silently compared with a jiwer number.
- Results files are committed to git. A model decision that is not
  backed by a results file in this directory did not happen.

## Verifying the harness itself

```bash
# Help must print with no model or data present:
python3 benchmarks/bench.py --help

# Smoke test with a dummy command and 0.5 s silent WAVs:
python3 benchmarks/bench.py --manifest /tmp/manifest.jsonl \
  --label smoke --cpus 2 --mem-limit-gb 8 \
  -- python3 -c "import time; time.sleep(0.1); print('hello')" {audio}
```
