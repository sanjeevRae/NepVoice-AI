# Recipe v3 - full-run decisions (2026-12-02, after pilot + ChatGPT 8.5/10 + Gemini 6.5/10)

Both reviewers agreed on the core corrections; where they disagreed, the resolution is recorded.

| Decision | v3 choice | Source |
|---|---|---|
| Epochs | 20 planned, extend to 25 only on validation trend; cosine planned over 20 | both |
| Peak LR | 4e-4, warmup 2,500 steps, cosine floor 1e-5, clip 5.0, wd 1e-4 | between ChatGPT 3e-4 and Gemini 4-5e-4 |
| Model | **41.8M pilot architecture (12 blocks, d384) is the production candidate**; 76M deferred as challenger | both (deployment RTF is the binding constraint) |
| Vocab | Bilingual codepoint vocab from step 0 (Devanagari + lowercase Latin + digits + punctuation), single shared head | both on timing; codepoint kept over Gemini's BPE per recipe v2 cross-check |
| Mixture | Bilingual from the start (Gemini), natural union = ~60:40 NE:EN by duration; FLEURS eval-only | Gemini, against ChatGPT's staged plan; short prep removes the only reason to stage |
| Augmentation | Speed perturbation + SpecAugment (freq/time masks) from step 0 | Gemini |
| Blank bias | CTC blank logit bias initialised to -1.5 | Gemini |
| Batching | Fixed batch 32 + megabatch length-sorting (cheap duration proxy); true dynamic batching later if throughput disappoints | compromise |
| GPU | Single T4 (quota device-hours), runs of ~11 h, checkpoint every 1,000 steps + per epoch, resume from attached previous output | Gemini quota warning |
| Gates | NE val CER: ep2 <0.65, ep5 <0.40, ep10 <0.25, ep20 <0.15 target zone; EN CER tracked separately; stop if <0.002 gain over 2 epochs | merged (ChatGPT's NE gates were softer, Gemini's harder; midline taken) |
| Diagnostics | Every eval prints sample ref/pred pairs + pred/ref length ratio | ChatGPT |
| Known risk | Full-context attention now; chunk-aware fine-tune required before streaming deployment | both flagged |
