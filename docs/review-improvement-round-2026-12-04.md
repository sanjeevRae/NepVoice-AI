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

## Claude addendum (2026-12-04 ~15:07 NPT, Sonnet + Extra, same chat as round 2)

Claude's answer arrived after its free-plan limit reset. Chat:
https://claude.ai/chat/7d5fccc9-44bd-47f5-a48b-cc8c504a1dc9
Headlines, in its order:

1. **Throughput first.** ~1.9 s/step for ~170 s of audio is a small
   fraction of two T4s; likely input-bound, single-GPU, or padding-bound.
   Profile (~0.3 GPU-h): nvidia-smi, dataloader wait, DDP over
   DataParallel, GPU-side mel/SpecAugment, duration-bucketed batches of
   300-400 s/GPU, fused AdamW. Target 1.0-1.5 h/epoch.
2. **Schedule:** replace the cosine with constant LR (3e-4) + a short
   1-sqrt cooldown decided from the dev curve; snapshot every ~1,000
   steps for averaging; 12 epochs is under-trained, aim ~28 if
   throughput lands, else 16-18.
3. **Do NOT finish on the clean subset** (dissent from the cooldown
   swap): 97% retention is nearly a no-op and it locks in clean
   conditions while production is telephone audio.
4. **Language/length confound:** NE clips average 3.9 s, EN 12.6 s; the
   model has never seen Nepali longer than ~5 s but phone turns run
   5-15 s. Fix with concatenation augmentation (join NE+NE, NE+EN,
   EN+NE with joined transcripts, p~0.15) and test on concatenated
   10/20/30 s Nepali.
5. **Test-set honesty:** SLR54 has no official split; if the split were
   random by utterance, speakers and repeated phrases would leak.
   Report seen vs unseen test text separately.
6. **KenLM:** expect 12-25% relative WER gain on Nepali with
   domain-matched text, but only 0-8% on code-mixed with real downside
   risk; a synthetic code-mixed LM RAISED WER 48.7 -> 57.0 in one
   published zero-shot case. Word 3-gram over char 5-gram; business
   text (catalogues, FAQs, templated number/date sentences) is the
   winning LM source; Lamsal corpus is non-commercial, out.
7. **Vaani (ARTPARK-IISc, CC BY 4.0):** spontaneous image-prompted
   phone speech with code-switching tags; Nepali transcribed hours
   unclear (a slide reads "420h total / 38h transcribed"?) - verify.
8. **Richer telephone chain:** add MUSAN noise (CC BY 4.0), AMR-NB
   ~30%, packet loss 1-5% of frames, silence padding at clip ends,
   identical resampler in training and production. Current chain is
   only 8 kHz + mu-law.
9. **InterCTC:** yes, mildly (+3% step time, est. 2-5% relative).
10. **Teacher:** agreement-filtered pseudo-labels only (keep where
    teacher/student CER < 10%), Nepali-only segments; never SraVaani
    as an SLR54 label filter.

### Muse's fact-checks (2026-12-04)

- **Throughput: CONFIRMED and stronger than Claude knew.** NB11 puts
  the model on a single `cuda` device - no DataParallel, no DDP. One
  of the two T4s sits idle. (Autocast + GradScaler ARE on; Claude's
  fp32 guess was wrong. DataLoader: num_workers 4, pin memory on;
  duration-proxy pooling already limits padding.)
- **Split leakage: does NOT apply.** NB01's SLR54 split is
  speaker-disjoint by construction (527 speakers partitioned). The
  seen/unseen TEXT point still stands (phrases repeat across
  speakers) and is adopted for reporting.
- **Vaani: REAL.** HF API: ARTPARK-IISc/Vaani, licence tag cc-by-4.0,
  gated auto, language:ne present. Nepali transcribed hours still
  unverified - backlog item.
- Claude's calibration anchors (NepConformer 6.01% CER etc.) are
  fine-tuned pretrained models; not comparable to a from-scratch run.

### Decisions after the addendum

- **ADOPT - two-GPU smoke test before epoch 4.** Add DataParallel
  behind a flag in NB11 (save unwrapped state_dict so checkpoint keys
  stay identical). After epoch 3 lands, run a ~200-step resume smoke
  test: proceed only if step time improves materially AND the loss
  stays in the epoch-3 band. Otherwise epoch 4 launches on the proven
  single-GPU code. Effective-batch/LR effects get reported with the
  smoke result before the full epoch commits.
- **ADOPT - concatenation augmentation** in the epoch-5 NB11 revision
  (after code-mixed mixing lands in epoch 4; one change per epoch).
- **ADOPT - LM cautions:** no LM setting ships unless it also holds
  on the code-mixed eval set; no synthetic code-mixed LM unvalidated;
  business-text generation queued for a later word-LM revision.
- **ADOPT - eval backlog:** FLEURS-ne + Common Voice-ne scoring
  (NB15), seen/unseen text reporting, concatenated long-utterance
  test, non-speech false-insertion test.
- **ADOPT - Vaani verification** (Nepali hours, tag convention).
- **KEPT despite dissent:** the 24-epoch cosine (two of three AIs +
  adopted round-2 decision) and the epoch-20 curated cooldown swap
  (Meena's decision; telephony stays ON through it, which blunts
  Claude's main objection). InterCTC stays fallback-only; recipe v4
  is not stalling. Richer telephone chain goes on the roadmap behind
  concatenation, not stacked into the same epoch.
