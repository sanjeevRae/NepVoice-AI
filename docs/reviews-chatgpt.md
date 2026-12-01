# ChatGPT Review - NepVoice Plan

Date: 2026-12-01. Completed run: guest (no-login) default mode, 6.5/10,
proceed with changes. Thinking mode was not available without login in
the cloud browser. An earlier Thinking run in the user's signed-in
Chrome reached a preliminary 7/10, proceed with changes, but the
browser closed before the response finished and the draft was lost.
Chat: https://chatgpt.com/uc/6b0eacef-4170-83ea-aad4-5153a31c66dd

## Five demanded changes
1. Purpose-built small streaming student; do not assume distilling 430M
   automatically yields a good 60M model.
2. Code-switching is its own data and evaluation problem.
3. Numbers solved at the normalisation layer, not by blindly repairing
   the pretrained tokenizer.
4. Swar cloning out of the production critical path.
5. Design the whole pipeline around one shared two-core CPU budget.

## Key specifics adopted
- Students: 120M reference, 80M primary production target, 60M postponed
  until the 80M quality gap is understood. CTC first; RNN-T only if CTC
  misses latency/streaming requirements.
- Training: teacher adaptation -> supervised student -> distillation
  (combined CTC + KD loss; pseudo-labels if teacher logits are not
  accessible from the gated checkpoint) -> domain adaptation.
  Language-balanced sampling; per-category training contribution tracked.
- Numbers: three layers (spoken-form training labels, deterministic
  post-ASR normaliser, application formatting). Phone numbers are digit
  sequences and must never be converted to ordinary number words.
- Data: build our own 20-30 h high-quality code-mixed corpus first;
  quality over the 170 h ambition. Transcription style guide before
  collection. CC BY-SA share-alike interaction with model weights needs
  specific legal review; provenance for every artefact.
- Evaluation: code-mixed WER split by Nepali portions, English portions,
  switch boundaries, named entities and numeric expressions. Separate
  code-switch boundary test set. Model RTF and pipeline RTF reported
  separately. Latency metrics defined: VAD endpoint, ASR finalisation,
  LLM time-to-first-token, TTS time-to-first-audio, end-to-end first
  audio, barge-in latency; p50, p95 and worst.
- CPU scheduling: ASR priority while the caller speaks; LLM/TTS get the
  cores after finalisation. Partial transcripts may prepare intent but
  never execute irreversible actions.
- TTS: PAWP test corpus of 100 Nepali + 100 English + 100 code-mixed
  sentences plus number-heavy cases, native-listener evaluated.
  Investigate a Piper/VITS-family alternative so PAWP is not the only
  candidate. Add a curated pronunciation dictionary.
- First milestone: NepVoice ASR V1 (80M streaming Conformer CTC, INT8
  ONNX) before LLM, cloning or telephone integration.
