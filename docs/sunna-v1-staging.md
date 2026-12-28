# Sunna V1 staging + same-audio Turbo benchmark plan

Written 2026-12-25 (deploy prep 3). Frozen candidate and exam numbers:
release/sunna-v1-manifest.json. Service runbook: docs/deploy.md.
Nothing here authorises touching the live VPS neighbours (BLA,
OpenWA, Khata, OneWay): staging is read-only checks first, then a
separate service on free ports, production only after the gates below.

## 1. Staging resource check (read-only, before any install)

Run on the target box and record the output verbatim; do not guess
sizes from other projects.

    nproc; free -h; df -h / /opt; uptime
    ss -tlnp | grep -E ':(8080|8090)\b'   # must be empty, else pick free ports
    docker ps --format '{{.Names}} {{.Status}}'   # neighbours, do not restart
    python3 --version; python3 -c "import onnxruntime; print(onnxruntime.__version__)"

Pass bars (target shape from docs/deploy.md: 2 vCPU / 8 GB, no GPU,
one simultaneous call):

- Free RAM headroom after neighbours: ASR FP32 pair is 230.02 MB on
  disk (manifest), brain Q8_0 GGUF ~0.64 GB on disk; measure resident
  set at smoke time, do not assume disk size equals RAM. Abort staging
  if free RAM cannot hold both plus the PAWP pair with swap untouched.
- Disk: artifacts + code + logs; leave the neighbours' volumes alone.
- Ports 8080 (service) and 8090 (llama-server) free, or record the
  replacement ports in the env, never by stopping a neighbour.
- Bind 127.0.0.1 only. No public port for staging.

## 2. Staging smoke (after artifacts land per docs/deploy.md section 3)

1. Pull artifacts with `python3 scripts/pull_sunna_assets.py`
   (dry-run first; needs kaggle CLI + Meena's credentials on the box,
   copies only the five pinned ASR files, then self-verifies), or
   verify already-landed artifacts against the manifest before
   starting:
   `python3 scripts/verify_sunna_assets.py --assets-dir /opt/nepvoice/assets/asr`
   must PASS (ONNX pair + size band, vocab 127 tokens, both LMs
   present/distinct/ARPA-shaped, best.pt sha256_16 ef3c9f7004a651aa
   if pulled). It prints the NEPVOICE_* export lines on PASS.
2. `python3 -m pytest tests/ -q` green on the box.
3. `curl localhost:8080/health`: backends ready and `asr_modes` lists
   all four modes (normal, formal, mixed, english). Fewer than four
   means an LM file is missing and routed alpha/beta is NOT in effect
   for those modes (single-LM fallback); fix before judging quality.
4. /transcribe one known clip per mode; unknown mode must return 400.
5. Real-voice smoke: Meena recording or a test call, normal mode
   first. This gate is Meena's ears, not a metric. Production waits
   for it, plus the V15b verdict (manifest pending list).

## 3. Same-audio Sunna vs Turbo benchmark (before any public claim)

Result 2026-12-28 (NB76 V2 + audit V3, setup proven: decoder prompt
ne [50258, 50313, 50360, 50364], greedy, language forced): Sunna
beats ZERO-SHOT base Whisper Large Turbo on the same Nepali audio:
normal WER 0.1419 vs 1.2552, formal 0.3020 vs 0.8999, mixed 0.4075
vs 1.3552; Turbo wins english 0.1066 vs 0.2060. The old Turbo
references 0.1476 normal / 0.3956 formal are FINE-TUNED Turbo
numbers, not base Turbo, so never claim Sunna beats fine-tuned
Turbo from this benchmark. Record:
benchmarks/results/same-audio-2026-12-28.json. Turbo is
benchmark-only: never training data, never labels (locked rule).

Protocol:

- Sets, identical selection to the routing exams: normal = NE val
  first 1000 rows; formal = FLEURS-ne test 300 spaced rows (exam-only,
  never trained on); mixed = CS eval 300 rows; english = EN val 500.
  Headline set is normal; the other three are reported alongside.
- Sunna hyps: frozen V1 candidate, routed LM per set (manifest
  routing table), beam settings exactly as NB73.
- Turbo hyps: Whisper Large Turbo, language forced per set (ne for
  normal/formal, en for english, ne for mixed), temperature 0, no
  initial prompt, no vocabulary biasing. Record model revision,
  library + version, and every decode flag in the result file.
- Both write JSONL {"id", "text"} with the same ids as the refs file.
  Raw outputs saved unedited; all normalisation happens in the scorer.
- Score with benchmarks/same_audio_score.py (refuses id mismatches).
  Report all three scorings: canon_both (headline), exam_style
  (continuity with 0.1419), punct_strip (punctuation sensitivity).
- Claim rule: public beats-Turbo wording only if Sunna WER < Turbo
  WER under BOTH canon_both and punct_strip on the normal set, same
  rows, same engine. A tie or a punctuation-only win is not a claim.
- Where it runs: a Kaggle GPU notebook is fine for Turbo inference
  (benchmark-only use) once quota allows; Sunna hyps can come from
  the same notebook run as the routing exam or from staging ONNX.
  Do not burn the V15b training quota on this; it queues behind V15b.
- Result lands in benchmarks/results/ with the raw JSONL kept, and the
  manifest turbo_reference line updated to the measured same-audio
  numbers, win or lose.
