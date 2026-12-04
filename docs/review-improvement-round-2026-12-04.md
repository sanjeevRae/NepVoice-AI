# Improvement review round — 2026-12-04

Brief: project state at epoch 1 (NE CER 0.2063, EN CER 0.2850, greedy, no LM),
constraints (2 vCPU / 8 GB, ~30 GPU-h/week, commercial licences only, phone
calls in Nepal), seven questions (ranked gains per GPU hour, decoding, data,
training budget, architecture, evaluation, what NOT to do).

Modes that actually ran (Meena's Chrome, free plans):
- ChatGPT: **Deep Research**. Chat: https://chatgpt.com/c/6b1240b8-8070-83ec-ab1c-8a27c62f4bef
- Gemini: **Auto** (Deep Research errored, then stalled ~13 min; deeper modes Pro-gated). Chat: https://gemini.google.com/app/0b44693a1a45d93d
- Claude: **Sonnet, Extra effort** — paused mid-research by the free-plan
  limit ("free usage returns at 3:05 PM"). No answer delivered. Chat:
  https://claude.ai/chat/7d5fccc9-44bd-47f5-a48b-cc8c504a1dc9 — resume after
  15:05 NPT 2026-12-04.

## Honesty note

ChatGPT's and Gemini's answers are strikingly similar — same rankings, same
figures (e.g. "~63% of English words transliterated by SraVaani", the same
KenLM build commands, the same 120k–180k update range). Treat them as ONE
strong consensus view, not two independent confirmations. Specific figures
(63%, expected gain ranges) are the models' estimates, NOT measured facts.

## Verified by Muse

- **The code-switched corpus is real.** `DOAIxILPRL-KU/nepali-english-codeswitched`
  exists on Hugging Face (checked via the HF API 2026-12-04): licence tag
  MIT, gated "auto" (click-through agreement on Meena's HF account),
  description confirms intra-sentential code-switching with Nepali in
  Devanagari and English in Latin script. NOT yet verified: exact clip
  counts (claimed 10,000 train + 300 eval), sample rate (claimed 16 kHz),
  transcript samples. Verify at ingestion before training on it.
- **Our subsampling is already 4×** (two stride-2 conv layers) — the
  reviewers' "check this now" item is satisfied.
- Depthwise conv kernel is the torchaudio Conformer default (31); the
  reviewers' kernel-15 preference is a v2 note only, not a reason to restart.

## Consensus (both delivered answers agree)

1. **The bottleneck is distribution, not capacity or hours of monolingual
   data:** zero telephone audio and zero code-switching in training.
2. **Telephone augmentation is the #1 fix** (free): 8 kHz downsample +
   µ-law/AMR simulation + back to 16 kHz, 50% of utterances, from the next
   augmentation epoch. Shipping without it risks telephone WER 1.5–2.5×
   the clean WER. Build a telephone-degraded EVAL set first and measure.
3. **Real code-mixed data is the #1 dataset:** 10–25 h, Devanagari + Latin
   in the same utterance. Expected 35–55% relative WER cut on code-switched
   utterances (estimate). Check the MIT corpus above before recording our own.
4. **Beam search + KenLM now, not at the end** (zero GPU): pyctcdecode,
   5-gram pruned KenLM (< 150–300 MB), beam 32–50. Expected Nepali WER
   −18–28% relative once greedy CER is ~10–13%; code-mixed −10–18%, and
   only if the LM corpus contains code-switched text (formal-news-only LM
   will fight English words). LM data: transcripts ×3 + Nepali web text
   50–100M words + 500k–1M domain code-mixed template lines ×10–20.
   Tune blank penalty (−0.2…−0.5) and LM weight on a held-out dev set.
5. **12 epochs under-trains.** ~64k updates vs the 120k–180k a 45M
   Conformer with augmentation typically needs. Extend to ~24 epochs by
   re-anchoring the cosine NOW (LR ~1.5e-4 at epoch 12, 1e-5 at epoch 24);
   do not bolt extra epochs onto a finished schedule.
6. **Free extras:** EMA / checkpoint averaging (+1–2% relative, estimate);
   temperature scaling before LM fusion.
7. **InterCTC: no restart for it** (both agree). BPE: no. Neural LM
   rescoring on 2 vCPU: no. More monolingual data first: no.
8. **Teacher warning (both, strongly):** raw SraVaani pseudo-labels would
   teach the model to write English in Devanagari. Teacher stage stays
   last, filtered to pure-Nepali utterances or normalised first.
9. **Evaluation suite before real calls:** 8 kHz codec-degraded WER
   (target < 5 points absolute worse than wideband), code-switched entity
   WER + script-confusion rate, exact-match slot accuracy on a ~300-item
   business set (numbers, prices, dates, names), P99 latency on the real
   2 vCPU target with 10–15 s utterances, hallucination rate on silence /
   hold music, per-language CER reported separately (worst language, not
   the average).

## The one disagreement

Final-epoch curriculum. ChatGPT is sceptical of the curated clean subset
(only 3% removed; keep hard/noisy/telephone examples at the end instead).
Gemini keeps the clean subset but insists telephone augmentation stays ON
through it. **Decision: keep Meena's cooldown swap (curated subset for the
final epochs) AND keep telephony augmentation ON through the cooldown** —
this satisfies Gemini's condition and most of ChatGPT's concern.

## Decisions taken (2026-12-04, applied to NB11, commit follows this doc)

1. `EPOCHS` 12 → 24 (cosine re-anchors on resume). `CURATED_FROM_EPOCH`
   8 → 20.
2. Telephony augmentation wired: `telephony()` (8 kHz resample + µ-law
   quantise + resample back), `TELE_ON` from true epoch 3 (same epoch full
   SpecAugment + speed perturb start), `TELE_PROB = 0.5`. Epoch 3 is judged
   on clean CER AND the new phone-degraded eval.
3. Build next (CPU, no GPU): phone-degraded eval set + score the epoch-2
   checkpoint on it; KenLM + pyctcdecode on the epoch-2 checkpoint.
4. Code-mixed corpus: accept the gated agreement on Meena's HF account,
   verify counts / sample rate / transcripts, then shard it (new notebook)
   and mix at 10–15% from the first epoch that can take it.
5. Checkpoint averaging at the end (decode-side, free).

Not adopted: gradient accumulation (unproven need, added complexity);
InterCTC restart; anything CC BY-NC.
