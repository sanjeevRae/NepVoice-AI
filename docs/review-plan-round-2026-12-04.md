# Plan review round — 2026-12-04 (ChatGPT / Gemini / Claude)

Brief: full project state (pilot, v3 collapse, diagnostics verdict, recipe v4, live run at ep 0 step 4,000 loss 1.343), the plan (12 epochs → quality A/B → Phase D → teacher), six questions.

Modes that actually ran (Meena's Chrome, free accounts):
- ChatGPT: Thinking mode. Chat: chatgpt.com/c/6b11dd8d-3750-83e8-86c6-db7ecf06655f
- Gemini: Auto (Deep Think / Pro locked behind Google AI Pro). Chat: gemini.google.com/app/c6153176b36e7cf2
- Claude: Sonnet, effort Extra. Chat: claude.ai/chat/dec6b113-715a-4fae-ad77-14098cbc8beb

## Consensus (all three)
1. The 0.55–0.85 epoch-0 NE CER gate is too loose. Expected healthy epoch-0 NE CER: Gemini 0.28–0.42, Claude 0.28–0.45, ChatGPT 0.60–0.80 (outlier, conservative). Above ~0.55 with train loss ~1.3 means a train/eval mismatch, not slow learning. Judge epoch 0→1 by the improvement (≥0.05–0.15 absolute) as much as the level.
2. A full 12-epoch from-scratch curated-data A/B is low value: curation removed only 4,297 rows (3.0%), expected effect near seed noise. Cheaper alternatives: paired continuation from the best checkpoint (ChatGPT), curated data only for the final low-LR cooldown epochs (Gemini), or just adopt curated without a test (Claude).
3. Move the ONNX / INT8 CPU benchmark to NOW (epoch-0 checkpoint is enough; RTF does not depend on converged weights). Add gates: INT8 must be faster than FP32 and degrade CER <5% relative.
4. Code-switching is the biggest data gap: training data is monolingual NE + monolingual EN; there is no code-mixed train or eval set, yet code-mixed WER is a headline target. Build a small real code-mixed dev set; add phone-degraded (8 kHz) eval copies.
5. Add a decoding stage: beam search + small n-gram LM (KenLM) — free accuracy, no model parameters.
6. One augmentation change at a time. SpecAugment at epoch 1 is fine post-CMVN (fill 0 = mean), but ramp it; do NOT start speed perturbation in the same epoch.
7. Log the actual per-batch language mix. Duration-sorted pools can still yield mostly single-language batches (EN utterances average ~12.7 s vs NE ~3.9 s; the 83:17 mix is by utterance, ~61:39 by duration). Measure before changing the sampler.

## Disagreements
- Epoch-1 SpecAugment strength: ChatGPT most conservative (1 freq mask F≤6, 1 time mask ≤20 frames, 50%→75% of utterances); Claude middle (1 freq F≤10, 2 time masks ≤5% of length, 50% of utterances); Gemini strongest (F 15–20 ×2, T 40 ×2, 5% cap). Adopted: Claude's middle settings.
- Epoch budget: ChatGPT — 12 max, stop on plateau. Gemini — 12 is under-trained, aim 24–30 via AMP. Claude — switch cosine to warmup-stable-decay, let the curve decide.
- Teacher timing: Gemini wants distillation folded in early; ChatGPT/Claude keep it after the baseline, sequence-level pseudo-labels on NEW unlabeled audio only (gold labels beat teacher on SLR54). Teacher = official MIT SraVaani-1.0 base, NOT the CC BY-NC Nepal fine-tune.

## Fact-checks against our own code (Muse, 2026-12-04)
- Gemini's "enable AMP FP16 to halve epoch time": NB11 already trains with autocast + GradScaler (cell 6). Already done.
- Gemini's "254 h of audio": correct (NE ~154 h + EN ~100 h).
- Claude's step-time estimate (1.49 s/step) vs measured ~1.72 s/step: his GPU-idle suspicion is weakened but the dataloader profile is still worth 5 minutes later.
- NB11's actual epoch-1 augmentation before this round: SpecAugment 2 freq (≤10) + 2 time (≤25) masks on 100% of utterances, AND speed perturb 0.9/1.1 at 30% — both starting the same epoch. That is exactly what the reviewers warned against.

## Adopted (applied to notebook 11, commit "epoch1 aug ramp")
- Epoch 1 SpecAugment is now MILD: 1 freq mask (≤10), 2 time masks capped at 5% of utterance length, applied to 50% of utterances. Full strength from epoch 2.
- Speed perturbation delayed to epoch 2 (was epoch 1).
- Training loop now prints per-epoch batch mix: mean EN fraction + % single-language batches.
- Epoch-0 judging band updated: healthy NE CER ≤ ~0.50; 0.50–0.65 slow; >0.65 investigate mismatch. (The run itself is untouched; epoch 0 has augmentation off either way.)

## Adopted (plan order)
- Phase D (NB08 ONNX/INT8 RTF) runs on the epoch-0 checkpoint as soon as it persists, in parallel with epoch 1 training. INT8 gates added: faster than FP32, CER degradation <5% relative.
- Teacher stage stays after the baseline; sequence-level pseudo-labels on new unlabeled audio only.
- LM + beam-search decoding added to Phase E scope.

## Decision (Meena, 2026-12-04)
Quality-data directive vs the unanimous reviewer pushback: (a) keep the original plan — full from-scratch quality run (NB07 ready) + adoption gate, ~26 GPU-h; (b) paired continuation A/B from the best v4 checkpoint, ~4–5 GPU-h; (c) no A/B — train full data, switch to curated rows for the final cooldown epochs only (Gemini). Meena chose (c) the cooldown swap, and wired into notebook 11 the same day (CURATED_FROM_EPOCH = 8; the epoch 8+ runs attach notebook 05's output). NB07 is on hold. Meena also gave standing authority: make the good calls without asking each time, and use the browser AIs whenever a review is needed.
