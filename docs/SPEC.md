# NepVoice AI - Specification Summary

Full specification as given by Meena on 2026-12-01. Key binding points:

- Cascade architecture: ASR -> LLM -> TTS, modular and streaming.
- ASR student sizes to compare: 120M, 80M, 60M. Start with 80-120M as the
  serious production candidate. Multi-script decoder: Devanagari Nepali
  plus Latin-script English, code-switching preserved.
- Brain: Qwen3-0.6B Q4 GGUF, llama.cpp, short context (512-1024 tokens),
  LoRA fine-tune, deterministic business tool layer.
- TTS: PAWP-TTS 1.5M fixed voice on CPU; Swar cloning on GPU worker.
  Never claim PAWP supports cloning. Never claim real-time cloning on
  2 CPU cores until measured.
- Training: free Kaggle T4x2 only. Checkpoints and manifests saved often.
- Data: commercial-safe licences only for training weights. CC BY-NC
  material is benchmark/research only. Speaker-disjoint splits.
  Transcript policy: Nepali in Devanagari, English in Latin, explicit
  conventions for numbers, currency, dates, acronyms.
- Quality targets (goals, not guarantees): clean Nepali WER under
  15-20%, clean English under 10-15%, code-mixed under 20-23%,
  telephone code-mixed under 25-30%. ASR real-time factor target < 0.5.
- Phases: 1 research/baselines, 2 data, 3 ASR training, 4 ASR
  optimisation, 5 brain, 6 voice, 7 pipeline, 8 low-end optimisation,
  9 real telephone tests, 10 release.
- No VPS is available yet: Phase 8 runs under simulated 2-core / 8 GB
  limits until a real server exists.
- Voice cloning only with the speaker's authorisation. No impersonation.
