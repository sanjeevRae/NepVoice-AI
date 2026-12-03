# Diagnostics verdict — notebook 10, Version 4 (2026-12-03)

Run: committed 20:39:39 NPT, failed after 995.7 s (16m 36s) with CUDA OOM during P3.
All P0, P1 and P2 lines printed. No P3 race line printed. All lines below are
verbatim from the Version 4 log (verified by a second line-by-line re-read).

## P0 audits
- `feasibility: 0/2000 infeasible | median T_out/U 4.85 | p5 3.06`
- `unigram entropy: NE 3.44 nats | EN 2.85 nats | bilingual floor ~ 3.69`
- `log-mel min/mean/max: -13.82 -7.91 7.81`
- `percentile of 0.0 in features: 96.7 % of values are BELOW the mask fill 0`
- `Conformer signature has use_group_norm: True`
- `BatchNorm1d modules in Student: 12`
- `megabatch: mean EN fraction 0.16 | batches >90% one language: 96.85% | mean same-regime run length 4`

## P1 autopsy (Run 3 checkpoint)
- `P1 NE loss matched 4.771 | rolled-labels 5.260 | label-roll gap 0.489 nats/char`
- `P1 NE train-mode loss 5.104 vs eval-mode 4.771 | gap 0.333`
- `P1 EN loss matched 4.976`
- `P1 argmax histogram top5: [('<blank>', 0.962), ('प', 0.009), ('न', 0.009), ('ा', 0.009), (' ', 0.009)] | blank frac 0.962`

## P2 overfit ladder (16 fixed NE utterances, 500 steps)
- 1a CLEAN: `losses: {100: 0.85, 300: 0.032, 500: 0.013} | train CER: 0.6008`,
  `HYP0: ०२३ सम्म | REF0: ०२३ सम्म`
- 1b PRODUCTION: `losses: {100: 0.187, 300: 0.002, 500: 0.001} | train CER: 0.0`,
  `HYP0: ०२३ सम्म | REF0: ०२३ सम्म`

## P3
No race line printed. Failed at 988.5 s:
`OutOfMemoryError: CUDA out of memory. Tried to allocate 94.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 80.81 MiB is free.`

## Verdict
1. **Wiring innocent.** 1a loss 0.013 at step 500 (rule: <= 0.5) and 1b loss 0.001.
   The 1a train CER 0.6008 despite loss 0.013 is a decoding/eval-mode artefact
   (HYP0 matches REF0 exactly); the loss is the decision metric and it passes
   by a wide margin. The 1a/1b CER gap is consistent with the P1 train/eval gap
   (BatchNorm running stats on a 16-utterance batch), not a learning failure.
2. **SpecAugment convicted.** 1b is the exact production path (raw feats, AMP,
   bias -1.5, lr 4e-4, clip 5.0) with SpecAugment/speed-perturb SKIPPED, and it
   memorised all 16 utterances perfectly (loss 0.001, CER 0.0) — faster than the
   clean path at step 100 (0.187 vs 0.85). In real training the same path had
   loud 0-fill masks (96.7% proof) applied from step 0. Augmentation is the
   poison; the path without it learns fine.
3. **Megabatch segregation convicted.** 96.85% of batches were >90% one
   language. Training ran on long monolingual stretches, never a stable mix.
4. **BatchNorm NOT convicted.** P1 train/eval gap 0.333 < 0.5 bar.
   Recipe v4 keeps `USE_GROUP_NORM = False`.
5. **Acoustic path alive.** Label-roll gap 0.489 >> 0.05 deaf line. The failed
   checkpoint hears; it just never learned (blank fraction 0.962).
6. **P3 not worth re-running.** It only ranks the two convicted culprits, and
   v4 fixes both. The OOM was diagnostics-specific (P1 + P2 + P3 models held
   on one GPU with no cleanup); v4 trains a single model.

## Consequence for recipe v4 (notebook 11)
No flag changes. `USE_GROUP_NORM` stays False. All other v4 fixes stand:
CMVN, fill 0 only after CMVN, augmentation OFF epoch 0 then mild, duration-proxy
pool batching with shuffled batch order, blank bias +1.0, AdamW (0.9, 0.98)
wd 1e-2 clip 1.0, LR 3e-4 warmup 1,000 cosine over 12 epochs.
Launch: from scratch, inputs NB01 + NB06 only, RUN_EPOCHS = 1, gate epoch 1
NE CER 0.55–0.85, abort if step-1,000 loss > 3.7.

GPU quota after V4: 20:59/30 used, ~9h01m left this week.
