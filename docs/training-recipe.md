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
