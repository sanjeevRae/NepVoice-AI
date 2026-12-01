# Gemini Review - NepVoice Plan

Date: 2026-12-01. Model: Auto (strongest available; Pro options were
paywalled on the signed-in account, and the cloud guest session offered
Auto only). Two independent runs (signed-in Chrome + cloud guest) agreed.

Score: 5.5 / 10 - Proceed with changes

Signed-in chat: https://gemini.google.com/app/f0362e2ca67b0b4e

## Main failure points named
1. CPU contention on 2 vCPU across VAD + ASR + LLM + TTS + audio I/O.
2. Distilling a 449M TDT-CTC teacher to a small INT8 student while fixing
   digits and preserving code-switch script is a research task, not a step.
3. Commercial-safe code-mixed data scarcity is the binding constraint.
4. Swar (diffusion/F5) must never sit in the live call path.

## Changes demanded
- Pick ONE primary student size first; sweep others only if gates fail.
- Student: streaming Conformer/FastConformer CTC, not a heavy transducer.
- Numbers: spoken-form normalisation in training labels plus a
  deterministic normaliser between ASR/LLM and LLM/TTS; the tool layer,
  not the LLM, formats exact figures.
- Synthetic code-mixed data via PAWP TTS, capped at 15-25% of hours,
  labelled synthetic, heavily augmented; human-verify numbers/entities.
- Telephone augmentation during training: 8 kHz round-trip, mu-law/codec
  simulation, noise mixing, SpecAugment.
- Distillation: feature-level + logit distillation, not hard labels only.
  Static INT8 calibration on representative mixed/noisy set; report
  per-script WER, not only aggregate.
- Strict thread budgeting; clause-level streaming TTS; short replies.
- PAWP listening test in Stage 1, before it is trusted as the voice.
- Swar: async/GPU worker only, automatic fallback to PAWP; CC BY-NC
  English route stays off; CC BY-SA share-alike noted for distributions.

## Recommended order
1. Baselines + CPU harness (done: benchmarks/bench.py)
2. Commercial data + normaliser
3. Teacher, distillation, INT8 with WER/RTF exit gate
4. Voice loop + barge-in under simulated limits
5. Telephony, async Swar, release
