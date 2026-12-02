# Gemini review of full-run plan (2026-12-02)

Mode actually run: Gemini guest, "Auto" only (stronger modes sign-in-locked; cloud browser, per laptop-close rule). Score: **6.5/10, proceed with changes.** Chat: https://gemini.google.com/app/799c019fd6bae09a

## Key recommendations
- Epochs: 20-25 on the combined ~254 h mixture. 35 epochs at 76M = 160-175 GPU-hours, not feasible.
- LR: peak 4e-4 to 5e-4, warmup ~10% of steps (4,000-5,000), cosine floor 1e-5 (not zero) or tri-stage schedule.
- SpecAugment from step 0, not held back; without it a large model overfits by epoch 12-15.
- Batching: dynamic batching by audio seconds (140-200 s/GPU/step), DDP + grad accumulation; keep total optimizer steps >= 60,000. Claims epoch time could fall 25-35% vs fixed batching.
- Mixture from the START, not Nepali-first: vocab/head lock-in and catastrophic forgetting risk; LibriSpeech prep is ~15 min so do it first. FLEURS = validation/test only. Natural union is already ~60:40 NE:EN by duration.
- Quota warning: Kaggle's 30 h/week counts GPU-device hours, so T4 x2 halves wall-clock budget to ~15 h/week. Plan cadence: 2 runs x 7.5 wall-hours/week.
- Model size: cap production model at ~35-45M (14-16 blocks, d 320-384). 76M endangers the 2-vCPU streaming RTF target. Add CTC blank-logit bias init (-1.0 to -2.0) to escape the blank trap early.
- Streaming: train with dynamic chunk causal masking (U2/WeNet style) from step 0; full-context training then chunked inference can cost +15-30% relative WER.
- Vocab: replace codepoints with joint SentencePiece BPE ~256-512 tokens (conjunct fragmentation + CTC frame-budget argument).
- CER gates (NE / EN): epoch 2 <0.65/<0.55 (stop if >0.75), epoch 5 <0.35/<0.25, epoch 10 <0.20/<0.14, epoch 18-22 <0.14/<0.10; stop when improvement <0.002 over 2 epochs.

## Where I (Muse) did not follow it
- BPE vocab: recipe v2 already cross-checked codepoints twice; frame-budget math fits SLR54/LibriSpeech utterance lengths. Kept codepoints for v1; BPE recorded as fallback if deletion errors dominate diagnostics.
- Chunk-causal training from step 0: torchaudio Conformer has no native chunk masking; recipe v2 already schedules dynamic-chunk curriculum later. Full-context Stage B now, chunk-aware fine-tune before deployment; risk logged.
- DDP x2: quota device-hour burn + complexity; single T4 with dynamic-ish batching instead.
