# Recipe v4 - merged decisions (2026-12-03)
Reviews: docs/review-collapse-chatgpt.md (Think), docs/review-collapse-gemini.md (Auto), docs/review-collapse-claude-sonnet.md (Sonnet, Extra). All three agree on the core; Claude adds the BatchNorm mechanism, ChatGPT the CTC-feasibility audit, Gemini the EN-oversample option (NOT adopted - keep natural mixture per ChatGPT).

ADOPTED for v4:
- Features: per-utterance CMVN on log-mel (mean/var per bin over time); SpecAugment fill 0 only AFTER CMVN. Padding value 0 (= mean after CMVN).
- SpecAugment: OFF until step 2,000, then mild: 2 freq masks F<=10, 2 time masks T<=25 with 5%-of-length cap. Speed/tempo perturb OFF until step 2,000, then 0.9/1.1 at 30% with feasibility recheck.
- Blank bias: 0 in diagnostics; +1.0 in the v4 run (never negative).
- Optimizer: AdamW betas (0.9, 0.98), wd 1e-2, clip 1.0 (after unscale), peak LR 3e-4, warmup 1,000, cosine to 1e-5 over the planned run; FP32 log-softmax + CTC.
- Batching: pools of 2,048 mixed items sorted by AUDIO duration, batches of 32, batch order shuffled. No text-length sorting. Natural 83:17 mixture (no oversampling in v4; revisit if EN lags after epoch 3).
- Curriculum: NE+EN from step 0 but augmentation delayed (above). NE-only phase NOT adopted initially - the P4 sampler race decides; if bilingual-shuffle also stalls, adopt Claude's NE-first curriculum.
- BatchNorm: test use_group_norm=True availability in diagnostics; P1 train/eval loss gap decides whether v4 switches to GroupNorm.
- Intermediate CTC (block 6, 0.3): fallback only, if v4 stalls past step 2,000 (loss > 3.0).
- Data audit gates before any v4 run: CTC feasibility T_out >= U + repeats (+2 margin) computed for all items at 1.0x; infeasible items filtered and counted; vocab coverage zero unknowns; NFC normalisation confirmed.
- Eval every 1,000 steps on fixed NE+EN val subsets; abort rule: step 1,000 loss > 3.7 or pred/ref ratio < 0.20 with < 8 distinct predicted chars -> stop.
- Sanity band (merged, conservative - ChatGPT/Claude over Gemini): step 500 loss 3.2-3.8; step 2,000 loss 2.5-3.3 with diverse tokens; epoch 1 NE CER 0.55-0.85; healthy escape = loss clearly below the ~3.4 bilingual floor by step 2,000.

DIAGNOSTICS FIRST (notebook 10, < ~1 GPU-hour): P0 audits (feasibility, feature stats, sampler simulation, entropy floors, torchaudio BN/GroupNorm check) -> P1 autopsy of Run 1 checkpoint (label-roll gap, train/eval gap, histograms) -> P2 overfit ladder (clean vs production path) -> P3/P4 short races only if P1/P2 leave doubt. No long run until the overfit test passes and the autopsy names the mechanism.

## Amendment 2026-12-04: resume-label bug (found after epoch 1)

**Bug:** `save_ckpt` stored the training-loop epoch, which was 0 in every resumed run (the checkpoint's saved epoch was 0, so `start_epoch` was always 0). The per-epoch augmentation gates (`epoch >= 1`, `epoch >= 2`) therefore NEVER fired. Epochs 0 and 1 both ran clean, with no augmentation at all — epoch 1 still improved (NE CER 0.3347 → 0.2063), but the planned mild-SpecAugment ramp never happened.

**Fix (NB11):**
- Resume now derives the true epoch from the step count: `start_epoch = global_step // steps_per_epoch` (5,325 steps/epoch). The step count is the only honest epoch counter.
- Augmentation is keyed to `FIRST_AUG_EPOCH = 2`: true epoch 2 = first aug epoch (mild SpecAugment, 50% of utterances, no speed perturb); true epoch 3 = full SpecAugment + speed perturb. One change per epoch, as the reviewers required.
- The curated swap (`CURATED_FROM_EPOCH = 8`) still keys off the true epoch, so it now lands at true epoch 8 as decided.
- LR schedule was never affected (it keys off `global_step`).

## Amendment 2026-12-04 (improvement review): 24 epochs + telephony augmentation

Source: docs/review-improvement-round-2026-12-04.md (ChatGPT Deep Research +
Gemini Auto; Claude paused on the free-plan limit, answer pending).

- **EPOCHS 12 → 24.** 12 epochs = ~64k updates, which under-trains a 45M
  Conformer with augmentation (reviewers: 120k–180k updates typical). The
  cosine re-anchors on resume: LR ~1.5e-4 at epoch 12, 1e-5 at epoch 24.
  CURATED_FROM_EPOCH moves 8 → 20 (cooldown = final epochs of 24).
- **Telephony augmentation from true epoch 3** (same epoch full SpecAugment
  + speed perturb start): `telephony()` degrades 50% of utterances
  (16k → 8k resample, µ-law quantise, → 16k) so the model sees band-limited
  phone audio in training. Both reviewers ranked this the #1 fix: the model
  has seen zero telephone audio, and the deployment is phone calls.
  Telephony stays ON through the curated cooldown (no narrowband forgetting).
- Epoch 3+ is judged on clean CER AND a phone-degraded eval set (to be built
  on the epoch-2 checkpoint, CPU-only).

## Amendment 2026-12-04 ~15:11 NPT — curated cooldown swap DROPPED
Meena reversed his 2026-12-04 cooldown-swap decision ("what is the best
case scenario, do that") after the full AI panel was in: Claude advised
against finishing on the clean subset (pushes the model away from
production telephone conditions; 97% retention made it nearly a no-op
anyway) and ChatGPT leaned the same way. `CURATED_FROM_EPOCH` is now 99
(disabled): epochs 20-23 train on the full mix like every other epoch,
telephony augmentation stays on to the end, and the NB05 output no
longer needs attaching to cooldown runs. NB07 stays on hold.

## Epoch-7 revision: code-switched mixing (branch cs-mix, commit cd43f62)
- NB14 output (10,000 CS train rows, 31.78 h) joins the pool: each row seen twice per epoch (CS_REPEAT=2) -> ~10.5% of the mix (target 10-15%). CS items get the same SpecAugment/speed/telephone treatment as NE/EN (one change at a time: CS mixing is the epoch-7 change; concatenation waits for epoch 8+).
- Filters at load: drop CS rows with >250 chars (proxy for the 22 clips >15 s; NB14's jsonl has no duration column) and any row with a character outside the vocab (encode() would silently map it to <unk>).
- steps_per_epoch FROZEN at 5325: the epoch consumes the first 5325 batches of the shuffled order and the tail (~20k items) rotates out next epoch. This keeps resume math (global_step // 5325) and the cosine schedule (total 127,800 steps) exact across the CS boundary — verified by local simulation (37275 -> ep7, 42600 -> ep8, CS frac in epoch 0.1052).
- CS audio reads from cs_shards/cs_train-*.tar, members {row:08d}.flac — same pattern as the NE/EN shard readers. NB16 (16_cs_smoke.ipynb) runs NB11's loader cells verbatim on CPU to prove the path before the GPU run.

## Epoch-7 failure: CUDA OOM at step 39800 (2026-12-05 ~08:58 NPT)
- V2 of the epoch-7 notebook died after 4881.8 s with "OutOfMemoryError: CUDA out of memory. Tried to allocate 15.00 GiB" in scaled_dot_product_attention, right after "ep 7 step 39800 | loss 0.601 | 4313s". Losses were healthy (0.60-0.64 band, step-38300 check 0.626) - augmentation is NOT the cause. The trigger is a long CS clip in the batch: CS clips run to >60 s while the DataLoader pads a 32-item batch to its longest item, and attention memory grows with B*T*T.
- Last checkpoint saved: step 39000 last.pt (sha 2b9a188fe2575ebc). No eval was produced; epoch 7 has no CER.
- FIX (branch cs-mix): (1) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True set before torch touches the GPU; (2) MAX_FRAMES=2000 (20 s): a batch padded longer than this is split into ceil(max_frames/2000) chunks with gradients accumulated, so one global step still takes exactly one optimizer step (tlens offsets slice the flat targets; loss divided by n_chunks). Batches at or under 2000 frames run exactly as before (n_chunks=1, all of epochs 0-6 prove that path safe). NB23 proves the guarded step on a synthetic worst-case batch (32 items x ~55 s) on a real T4 before the resume.
- RESUME PLAN: V3 of the epoch-7 notebook, inputs NB01 + NB06 + NB14 + the epoch-7 V2 output (ONLY checkpoint input, last.pt step 39000). A resumed run executes a full 5325 batches from step 39000 (global_step 39000 -> 44325); the LR schedule keys off global_step so it stays consistent.

## Epoch-8 revision: concatenation augmentation (branch concat-aug)
- Adopted from the 2026-12-04 Claude addendum for the NE-length gap and inter-sentential switching; held until epoch 8 so epoch 7's CS mixing proves itself alone first (one change at a time).
- `CONCAT_FROM_EPOCH = 8`, `CONCAT_P = 0.15`: in `Mixed.__getitem__`, after loading the primary item raw (new `_raw(k)` helper - same loaders/texts as before), a second random item (any kind) is joined with a 0.25 s silence gap, transcripts joined by a space. The joined item then goes through the usual telephony/speed/SpecAugment pipeline unchanged.
- Cap `CONCAT_MAX_S = 20.0` s: joins that would exceed it are skipped, so feature lengths stay bounded (local logic simulation: effective join rate ~11.9% after cap rejections, max joined duration 19.99 s, gate-off leaves items byte-identical).
- Batching is unaffected: concatenation happens inside `__getitem__` at load time; the megabatch order still sorts on the original items. The aug print gains `concat=True/False`.
- NB20 (20_concat_smoke.ipynb) proves the path on CPU before the GPU run: baseline vs forced-concat feature lengths on real items + the realistic p=0.15 path over 200 fetches.
