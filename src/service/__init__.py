"""NepVoice HTTP service: the stage-by-stage voice engine Open-Call calls.

Contract (docs/open-call-integration.md):
  GET  /health     -> {"ok": true}
  POST /transcribe raw 16 kHz mono s16le PCM      -> {"text": ...}
  POST /respond    {"text", "context": {"kbContext"}} -> {"text": ...} (kbContext only, short)
  POST /synthesize {"text"}                        -> raw 24 kHz mono s16le PCM

Standard library only at the HTTP layer; heavy backends (onnxruntime,
llama.cpp server) load lazily so the service starts resident and reports
per-backend status on /health.
"""
