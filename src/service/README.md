# NepVoice service

The stage-by-stage voice engine Open-Call calls (contract: docs/open-call-integration.md).

Run: `python3 -m src.service` (env: NEPVOICE_HOST/PORT, NEPVOICE_ASR_ONNX,
NEPVOICE_VOCAB, NEPVOICE_TTS_DIR, LLAMA_SERVER_URL, NEPVOICE_ASR_THREADS).

State (2026-12-04):
- HTTP layer + contract: done, stdlib only, 8 contract tests pass (tests/test_service.py).
- /respond: done - llama.cpp path with kbContext-only system prompt, plus an
  extractive fallback that never invents; filler policy wired (TTS-text form only).
- /transcribe: ONNX FP32 backend written (Phase D decision); needs the exported
  asr_fp32.onnx + sidecar + vocab.json from an NB08 run at deploy time, and the
  features.py golden-sample check against torchaudio before production.
- /synthesize: PAWP-TTS backend stub - input wiring lands with the model files.
