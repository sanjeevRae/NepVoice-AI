# ChatGPT review of full-run plan (2026-12-02)

Mode actually run: ChatGPT guest / standard (no Thinking toggle available without login; cloud browser, per laptop-close rule). Score: **8.5/10, proceed with changes.**

## Key decisions recommended
- Epochs: do NOT commit to 35. Target 20, extend to 25-30 only if validation justifies.
- LR: peak **3e-4** (not 6e-4), warmup 1,000-1,500 steps, cosine to 1e-6, weight decay 1e-4, grad clip 5.0, dropout 0.1. Schedule must be step-based and planned for the extension horizon, not decayed to min at epoch 20 if extending.
- Batching: prefer **dynamic batching by duration** (80-120 s of audio per GPU batch) over fixed 32; benchmark A fixed16 / B fixed32 / C dynamic before committing. Metric = hours of audio per GPU-hour + val CER, not utts/s. Grad accumulation only if memory forces it; mind CTC loss normalisation across microbatches.
- Staging: Nepali first is right, but Stage A = 4-6 epochs only, then bilingual continuation from that checkpoint (Stage B), then code-switch refinement (Stage C). Never finish Nepali completely then bolt English on (forgetting risk).
- **Build the final bilingual codepoint vocabulary NOW** (Devanagari + Latin + digits + punctuation, shared single output head) even though Stage A trains Nepali-only. Avoids output-layer rebuild and optimizer-state surgery later.
- Mixing ratio Stage B: 60% Nepali / 40% English by audio duration, not utterance count.
- Architecture: 41.8M pilot model is the primary candidate; 76M is a challenger that must earn its cost. Deployment constraint is CPU RTF on 2 vCPU, not RAM. Benchmark CER + INT8 CPU RTF before choosing. Also: full-context attention is not streaming; chunked/causal attention behaviour must be tested before the recipe is final.
- Chunking: 10-12 h runs standard; weekly split ~20 h train / 4 h experiments / 3 h eval / 3 h reserve. Checkpoint every 500-1,000 steps with optimizer + scheduler + RNG state, atomic writes. Checkpoint averaging of best 5 worth testing.
- CER gates (Nepali val, operational targets): >0.60 after 5 epochs = investigate; <0.45 by 10 = encouraging; <0.30 by 15-20 = strong; <0.20 very encouraging. Report per-language CER separately; never let an aggregate hide a collapse.
- Before scaling: diagnose pilot predictions on 100 val utterances (pred/ref character-length ratio, insertion vs deletion profile) to rule out a CTC alignment or preprocessing bug hiding behind "early training".
- Augmentation: speed perturbation alone is thin; add SpecAugment in later stages.
- Real code-switch data is the missing ingredient; monolingual NE + monolingual EN does not teach within-utterance switching. Prioritise even a small genuine code-mixed set for eval/fine-tune.
