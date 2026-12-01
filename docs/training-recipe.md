# Phase C Training Recipe (ChatGPT deep review, 2026-12-01)

Source: ChatGPT review round with an explicit think-deeply brief.
Mode honesty: guest mode, no Thinking toggle available without login;
the model reported 2m48s of work. Gemini cross-check pending.
Full chat: https://chatgpt.com/uc/6b0ee477-dcbc-83ea-926a-3405712cfc87
ChatGPT did not provide the requested closing confidence score.

## Central decision
Student-first. Never make Phase C depend on SraVaani logits. The
project must yield a competent supervised student even if the gated
teacher cannot be loaded or its posteriors cannot be extracted.

## Data reality check
SLR54 is ~154 HOURS (157,905 is the utterance count). FLEURS ~10 h per
language. Plan around ~174 h of real audio; verify decoded durations.

## Stage A - Teacher validation (conditional, 2-4 GPU h)
- Pin revision; baseline on 500 SLR54 val + 500 FLEURS ne + 500 FLEURS en.
- Test explicitly whether frame-level posteriors are exposed.
- Adaptation only via LoRA (rank 8, alpha 16, lr 1e-4) + CTC head,
  1-2 epochs, 85/15 ne/en sampling. Never full-fine-tune on free tier.
- Gate: Nepali WER improves, English does not regress, Devanagari
  preserved. If access fails, skip without blocking the student.

## Stage B - Supervised student (the foundation, 12-16 GPU h)
- Mix by sampling weight: SLR54 75%, FLEURS ne 10%, FLEURS en 15%.
- 3 effective epochs max, early stop on validation. AdamW, peak LR
  2e-4 -> 2e-5 cosine, warmup 5%, wd 1e-2, clip 5.0, BF16 else FP16.
- Duration-based batching: max 240 s audio per GPU microbatch (start
  120 s if OOM), grad accumulation 4, DDP on 2x T4, length buckets,
  max utterance 15 s (window long ones, never truncate transcripts).
- Keep 3 checkpoints: best overall / best Nepali / best English WER.
  Select by composite J = 0.5*W_ne + 0.25*W_en + 0.25*W_switch
  (switch term only once a real code-mixed val set exists).

## Student architecture (80M primary)
- 80-dim log-Mel, 16 kHz, 25/10 ms window/shift, 4x conv subsampling
  (2x stride-2 convs; NOT 8x - it hurts switch boundaries).
- 16 Conformer blocks, d_model 512, 8 heads, FFN 2048 Macaron,
  conv kernel 15 depthwise-separable, pre-LN, SiLU, dropout 0.1.
- Streaming: 640 ms chunks, 160 ms lookahead (right context 4 frames
  at 40 ms/frame), left cache 64 frames, conv cache 14 frames.
- Param budget: encoder 68-72M, total 75-85M. Assert the real count
  in the notebook; a nominal 80M that is really 105M is a fail.
- 120M reference only after the 80M passes its gate: 18 blocks,
  d 640, FFN 2560, same vocab and streaming policy.
- Vocabulary: character-level CTC on Unicode extended grapheme
  clusters (Devanagari conjuncts/matra handling tested explicitly),
  NFC only (never NFKC), Latin both cases + apostrophe, space, blank,
  unk. No 5000-piece SentencePiece for the student.
- Numbers: spoken forms in labels; phone numbers stay digit
  sequences and the model learns to emit digit characters. Report
  raw AND normalised WER; the normaliser never hides raw errors.

## Augmentation (from Stage B, not saved for Stage D)
Apply to ~50-60% of examples, controlled combos, never everything at
once: 8 kHz round-trip p=0.30; G.711 mu-law/A-law p=0.20; noise
p=0.30 SNR uniform 5-25 dB (keep clean examples in every batch);
reverb p=0.15 RT60 0.1-0.6 s; speed p=0.25 (0.90-1.10, 1.00 most
frequent); SpecAugment always, mild (2 freq masks width 10, 2 time
masks width 30, no time warp initially).

## Stage C - Distillation (6-8 GPU h, LR 3e-5 -> 3e-6, 1-2 epochs)
- Path A (posteriors accessible): teacher/student vocabularies DIFFER
  (5000 SentencePiece vs grapheme CTC), so direct KL on token IDs is
  invalid. Start with teacher-text alignment + supervised CTC; add
  posterior KL only after a verified token/frame mapping exists.
  Loss L = 0.65 CTC + 0.25 KD + 0.10 aux, KD ramped 0.05 -> 0.15 ->
  0.25 across the run; temperature 2 (test 1.5 / 3.0 small).
- Path B (transcripts only; prepare for this first): pseudo-labels in
  3 tiers by calibrated confidence (A >= 0.85 weight 1.0, B 0.65-0.85
  weight 0.4, C excluded), plus filters: invalid Unicode, script
  substitution, implausible length, number corruption. Combined loss
  L = 0.80 human + 0.20 pseudo; never above 30% pseudo until gains
  show on human-labelled validation. Pseudo-labelling is NOT
  posterior distillation; never claim it is.
- Mix: SLR54 55%, FLEURS ne 10%, en 10%, teacher-labelled 20%,
  synthetic code-mix 5%.

## Stage D - Domain adaptation (4-6 GPU h, LR 1e-5 -> 1e-6)
- Mix: clean SLR54 40%, FLEURS 5+5%, telephone-augmented 35%,
  synthetic 5%, real code-mixed 10% when the corpus exists (else move
  to telephone-augmented). Synthetic capped at 20% of hours.
- When the real corpus lands, adapt in a separate run with replay
  sampling; never replace the checkpoint with a narrow-domain model.

## Evaluation and gates (proposed, to be recalibrated on baselines)
- Sets: SLR54 val/test, FLEURS ne/en dev+devtest, future code-mixed
  set (aim 5 h, 100 speakers, 500+ switch boundaries), telephone set.
- Metrics: Nepali WER, English WER, switch-boundary error rate
  (first-two-tokens rule + boundary-window WER), number metrics
  (digit CER, spoken-number WER, phone exact-match), entity accuracy,
  streaming metrics (first partial latency, finalisation latency, RTF,
  peak RAM). Report utterance/word/speaker counts + bootstrap CIs,
  paired at speaker level. Maintain an error taxonomy.
- Stage B gate: NE WER <= 25%, EN <= 30%, noisy NE <= 35%, script
  preservation >= 98%, digit char accuracy >= 95%. If missed, fix
  data/vocab/alignment before distilling; never lower the gate to
  declare progress.
- Stage D gate: telephone NE WER <= 25%, clean regression <= 1.5
  points, phone exact-match >= 90%.
- Deployment gate: INT8 WER regression <= 1.5 points vs FP32, peak
  RAM <= 8 GB on 2 vCPU, stateful chunked ONNX (CTC collapse state
  across chunks), no full-utterance buffering.

## Kaggle survival rules
- Atomic checkpoints every 500-1000 steps with optimizer, scheduler,
  scaler, RNG and config hash; keep last known-good.
- 2x T4 is NOT one 30 GB GPU: DDP, per-GPU memory profiling.
- Storage budget inside 20 GB: audio+manifests 8, checkpoints 5,
  teacher outputs 2, logs/eval 1, temp 2, reserve 2. FLAC stays
  compressed; features on the fly; posteriors in FP16; keep 3
  checkpoints.
- Profile dataloader separately; GPUs idle means fix the input
  pipeline, not enlarge the model. Consider sharded (WebDataset)
  loading if per-file FLAC access bottlenecks.
- Experiment hierarchy with time boxes (smoke 30m, vocab 30m,
  augmentation 1h, pilot 2h, then main runs). One active training
  experiment at a time. Never start a 10 h job without a verified
  resume path. Weekly split: 27 h allocated + 3 h reserve.

---

# v2 Merged Corrections (Gemini cross-check, 2026-12-01)

Gemini (Auto, guest) scored the ChatGPT recipe 5.5/10 "rethink" and
landed real hits. Verified by hand before adopting: the parameter
math checks out (a d=512 Conformer block is ~5.8M params, so 16
blocks is ~96-105M total, NOT 80M). Adopted corrections:

## Architecture (corrected)
- Primary: 18 blocks, d=448, 7 heads, FFN 1792, kernel 15, 4x
  subsampling = ~76M true params. Fallback: 16 blocks d=448 (~68M).
- Left context 1280 ms (2 chunks), chunk 640 ms, lookahead 160 ms,
  algorithmic latency 800 ms; explicit right-padding flush on VAD
  end-of-speech so final words are never truncated.
- Vocabulary: NFC Unicode CODEPOINTS + Latin + digits (0-9 and
  Devanagari digits), ~160-220 tokens. NOT grapheme clusters
  (akshara vocab explodes into thousands of rare units). Virama is
  an explicit token so conjuncts compose.

## Training horizon (corrected)
- 3 epochs from scratch is far too few for CTC Conformer alignment.
  New plan: ~35 epochs (~45k steps), LR peak 6e-4, 3000-step linear
  warmup, cosine to 1e-5, clip 1.0, grad accum 2 x 120 s/GPU.
- Curriculum: epochs 1-12 full-context (alignment locks in fast),
  epochs 13-35 dynamic chunk sizes [320, 640, 960] ms.
- English floor: add LibriSpeech train-clean-100 (CC BY 4.0, 100 h).
  Mix: SLR54 65% / English (LibriSpeech + FLEURS en) 25% /
  FLEURS ne 10%. 10 h of English upsampled forever just memorises.

## Augmentation (corrected to two stages)
- Stage B: clean >= 50%. Only speed p=0.30, noise p=0.25 at SNR
  15-30 dB, mild SpecAugment. NO codec or 8 kHz degradation (it
  destroys the 3.5-7 kHz cues for Nepali aspiration/retroflex
  contrasts while alignment is still forming).
- Stage D: telephony as ONE coherent chain on 50% of examples
  (8 kHz -> G.711/AMR-NB -> noise SNR 5-20 -> 16 kHz), 8-10 epochs
  at LR 1e-4. Independent coin-flip stacking is dropped.

## Distillation (corrected)
- Frame-level KD is dropped entirely: ill-posed across 8x BPE
  teacher vs 4x codepoint student. Sequence-level KD only.
- Teacher runs OFFLINE (full-context) after LoRA adaptation.
  Pseudo-label filters: length-normalised logprob > -0.35, EXCLUDE
  any utterance containing digits (teacher tokenizer cannot
  represent them), NFC/script sanity check.
- Student loss: pure CTC, 0.85 main head + 0.15 intermediate CTC
  head (layer ~half depth). Stage C mix: 80% human + 20% SeqKD.

## Text hygiene (new, both reviewers missed it first round)
- Canonicalisation before vocab AND before scoring: NFC, strip
  ZWJ/ZWNJ, canonicalise nukta (precomposed vs decomposed) and
  chandrabindu/anusvara variants. Skipping this inflates WER 3-5%.
- Loanword script policy: a written lexicon rule for naturalised
  loanwords (stay Devanagari) vs non-assimilated English and
  technical terms (stay Latin), enforced identically in training
  text, synthetic generation and scoring. Contradictory supervision
  on identical acoustics causes script-flipping.
- CER is tracked beside WER everywhere (Nepali word-spacing
  variants swing WER 10-15% with identical meaning). Composite
  score J = 0.45 NE_CER + 0.25 EN_WER + 0.30 mixed error rate
  (CER on Devanagari words, WER on English words).

## Gates (recalibrated, still provisional until baselines land)
- Stage B: SLR54 test WER <= 14% and CER <= 4.5% (Gemini's claim;
  treated as a stretch target - published fine-tunes of much larger
  models sit near 16% on their own sets, so this gate is reviewed
  against the Notebook 02 baseline numbers before it binds),
  FLEURS ne <= 22%, FLEURS en <= 22% (with LibriSpeech in the mix),
  script preservation >= 98.5%.
- Deployment: Dynamic INT8 (weights INT8, activations/LayerNorm/
  attention FP32) instead of full static INT8; expected regression
  <= 0.6 points and RTF < 0.15 on 2 vCPU (to be measured, not
  assumed).

## Kaggle engineering (adopted)
- Pack audio into WebDataset tar shards (1000 utts/shard) in a
  private Kaggle Dataset: /kaggle/input mounts do not consume the
  20 GB working disk, and shard streaming fixes the 158k-tiny-file
  I/O bottleneck.
- Checkpoints: keep last + best only; best stored without optimizer
  state (~320 MB vs ~960 MB). Push to HF Hub every 2 epochs once an
  HF account exists (account still to be created).
- Gemini's epoch-time optimism (~14 min/epoch with torch.compile)
  is UNVERIFIED; the pilot run measures the real number and the
  schedule is rebuilt from it.
