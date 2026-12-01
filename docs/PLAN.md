# NepVoice AI - Plan v2 (merged reviews)

Merged 2026-12-01 from: the original specification, the verified
Phase 1 research (docs/research-verification.md), Gemini review
(5.5/10, docs/reviews-gemini.md) and ChatGPT review (6.5/10,
docs/reviews-chatgpt.md). Both reviewers: proceed with changes, and
they agreed on almost every change. Where they differed on the first
student size (Gemini 60-80M vs ChatGPT 80M primary / 120M reference),
this plan follows ChatGPT: quality first at 80M, because a too-small
model that fails code-mixing cannot be fixed by speed.

## Non-negotiable gates
1. Commercial-safe data only for training weights.
2. ASR quality and two-core feasibility are proven before the feature
   set expands. Voice cloning never blocks the core product.

## Phase A - Baselines (in progress)
- Benchmark harness on simulated 2-core / 8 GB limits (done:
  benchmarks/bench.py, docs/OPTIMIZATION.md).
- Fixed evaluation sets: Nepali, English, code-mixed, telephone, plus a
  dedicated code-switch boundary set and a numeric-expression set.
- Baselines: Kriti (Nepali-only reference), SraVaani (after HF access),
  Whisper Small (accuracy ceiling only).
- PAWP listening test: 100 Nepali + 100 English + 100 code-mixed
  sentences, number-heavy cases, native listeners. Investigate a
  Piper/VITS alternative in parallel.
- Qwen3-0.6B Q4 speed test under simulated limits.

## Phase B - Data foundation
- SLR54 + FLEURS + Common Voice prepared, speaker-disjoint splits.
- Transcription style guide frozen before collection: Devanagari for
  Nepali, Latin for English, disfluencies, numbers, switch boundaries.
- Own corpus programme: 20-30 h of consented, commercially licensed
  natural code-mixed recordings across regions, ages, speeds and
  phone/mic conditions. Quality over volume; 100-170 h is a later goal.
- Spoken-form number normalisation in all training labels.
- Synthetic code-mix via PAWP capped at 15-25% of hours, labelled,
  telephone/noise augmented. nepali-cs-asr v1 only after audit and
  filtering; v2 benchmark-only.
- Legal review: CC BY-SA share-alike interaction with trained weights.

## Phase C - ASR student
- Teacher adaptation on legal data (held-out set never trained on).
- Students: 120M Conformer CTC as reference, 80M as the primary
  production candidate. 60M only after the 80M gap is measured.
  CTC only; RNN-T postponed unless CTC misses requirements.
- Supervised training first, then distillation (combined CTC + KD
  loss; feature + logit distillation where accessible, otherwise
  pseudo-labels mixed with human labels, never teacher-only).
- Telephone augmentation in training: 8 kHz round-trip, codec and
  mu-law simulation, noise, reverb, speed perturbation, SpecAugment.
- Exit gate: per-category WER targets on clean and telephone sets,
  reported per script portion, switch boundaries, entities, numbers.

## Phase D - CPU feasibility (before LLM integration)
- INT8 ONNX export (static calibration on representative mixed set),
  stateful streaming inference, RTF and peak RAM under contention,
  prolonged-audio stability. Model RTF and pipeline RTF both reported.

## Phase E - Voice and conversation
- Fixed-voice TTS (PAWP or the validated alternative), pronunciation
  dictionary, clause-level streaming.
- Deterministic intent/tool layer expanded: tools and templates first,
  Qwen only for genuine conversation. Partial transcripts may prepare
  intent, never execute irreversible actions.
- CPU scheduler: ASR priority during speech; LLM/TTS after final.
  Strict thread caps per component.
- WebSocket pipeline with barge-in and response cancellation.
- Latency reported as: VAD endpoint, ASR finalisation, LLM TTFT, TTS
  TTFA, end-to-end first audio, barge-in latency (p50/p95/worst).

## Phase F - Telephony
- Codec test matrix, then OpenLine Android SIM integration, real
  NTC/Ncell tests, noise and interruption handling.

## Phase G - Release
- Weights, configs, provenance, licence inventory, model cards,
  evaluation scripts, reproducible two-core benchmark, install guide.

## Post-v1 (explicitly out of the critical path)
- Swar voice cloning as an async GPU-worker service with PAWP fallback.
- Voice enrolment system, multiple fixed voices, 60M student,
  Qwen3-1.7B, advanced conversational memory, expressive prosody.
