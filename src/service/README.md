# NepVoice service

The stage-by-stage voice engine Open-Call calls (contract: docs/open-call-integration.md).

Run: `python3 -m src.service` (env: NEPVOICE_HOST/PORT, NEPVOICE_ASR_ONNX,
NEPVOICE_VOCAB, NEPVOICE_LM_ARPA, NEPVOICE_ASR_ALPHA/BETA, NEPVOICE_TTS_DIR,
LLAMA_SERVER_URL, NEPVOICE_ASR_THREADS).

State (2026-12-09):
- HTTP layer + contract: done, stdlib only, contract tests pass (tests/test_service.py).
- /respond: done - llama.cpp path with kbContext-only system prompt, plus an
  extractive fallback that never invents; filler policy wired (TTS-text form only).
- /transcribe: ONNX FP32 backend done. Final export (NB08 on the epoch-18
  best checkpoint): asr_fp32.onnx + .onnx.data sidecar, RTF 0.027. Beam + LM
  decoder wired (src/service/beam.py, a faithful port of the NB17 engine;
  shipped alpha=0.6 / beta=1.5) - set NEPVOICE_LM_ARPA to the lm.arpa from the
  NB17 output (NOT lm.bin; the built-in scorer parses the .arpa). Non-speech
  gate wired (audio.has_speech; NB21 probes rejected, tests/test_vad.py).
  Features golden check PASSED 2026-12-09 (NB23: max abs diff 3.69e-04 vs
  torchaudio on real utterances, bar 1e-3). Still owed: gate re-check on real
  call audio at deploy.
- /synthesize: PAWP-TTS neural path DONE (own NumPy runner over the pinned HF
  graphs @ dfe0fd6f: encoder_dur -> progress length regulation -> frame
  decoder -> iSTFT; both language graph pairs smoke-tested, RTF ~0.03).
  Assets live in assets/pawp (gitignored). Text -> phoneme frontend WIRED
  2026-12-10: the author's package (Firojpaudel/PAWP_TTS @ 4c61307e, Apache
  2.0, approved by Meena) is vendored under vendor/pawp (gitignored) and
  reached via a bridge subprocess (src/service/pawp_bridge.py); GOLD_300
  acceptance 300/300 through the bridge. Host dependency: espeak-ng /
  libespeak-ng for out-of-lexicon English words (Nepali + common English
  words work without it). Listening test (adoption gate) still owed - Meena's ears.
- Tests: `python3 -m pytest tests/` - 34 passed (2026-12-10).
