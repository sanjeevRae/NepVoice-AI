# Gemini review: training collapse diagnosis (2026-12-03, Auto mode - deeper modes Pro-gated on the account)

Ranked causes:
1. SpecAugment zero-masking on unnormalized log-mel (0.0 vs silence -13.8) - loud broadband blocks every sample; loss saturates at single-token unigram entropy ~4.0-4.2. Fix: CMVN first, then mask to 0.0, or mask to the silence floor.
2. LR/clip/wd combo (peak 4e-4, clip 5.0, wd 1e-4) vs pilot (3e-4, clip 1.0, wd 1e-2): attention saturation early, near-zero gradients after.
3. Megabatch sorting by TEXT length + 5:1 NE:EN mixture: batches effectively monolingual/mono-length; collapse settles on a frequent Nepali token (matches ratios 0.34 NE / 0.06 EN).
4. Blank bias -1.5: suppresses the blank path CTC needs early; contributing, not root.
5. Vocab 127 rare tokens + possible subsampling length mismatch (note: our subsampling is custom Conv2d stride2/pad1 with lens (lens+3)//4, not torchaudio Conv2dSubsampling - formula concern partly moot, length check still valid).

Diagnostic protocol (<1 GPU-hour): Probe 0 static checks (encoder lengths >= targets, mel stats, token freq). Probe 1 single-batch overfit (aug off, blank 0, lr 3e-4 const, clip 1.0): loss < 0.3 in ~300 steps + exact decode clears wiring. Probe 2 600-step ablation (shuffle, no aug, blank 0, wd 1e-2): loss < 3.2 by step 600 convicts aug+bias+LR. Probe 3 CMVN + small masks + audio-length bucketing: track Probe 2 within +0.15.

Recipe v4 (Gemini): per-utterance CMVN; EN lowercase (vocab ~95-105); filter T_enc < L_target+2; EN 2x oversample; bucket by AUDIO length, shuffle batch order; blank bias +1.0; AdamW lr 2.5e-4 betas (0.9,0.98) wd 1e-2, warmup 1,500, cosine to 1e-5 over ~14 epochs, clip 1.0; SpecAugment OFF until step 1,500, then F=12/T=30 on CMVN features; speed perturb after 1,500.
Sanity targets: step 500 loss 3.2-3.6; step 2,000 loss 2.1-2.5, NE CER 0.62-0.72; 1 epoch loss 1.3-1.6, NE CER 0.38-0.46; abort rule: step 1,000 loss > 3.7 or ratio < 0.20 -> stop.
Caveat (Muse): Gemini's ~1h/epoch estimate contradicts our measured 2.15-3.2h/epoch on T4 x2; treat its step targets as indicative, not its wall-clock claims.
