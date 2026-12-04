# Parallel two-account plan — review round 2026-12-04

Brief: two Kaggle accounts (30 GPU-h/week each), one sequential 24-epoch
training chain, work split, cross-account risks, side experiments, schedule.

Modes that actually ran (Meena's Chrome, free plans):
- ChatGPT: **Deep Research**. Chat: https://chatgpt.com/c/6b1247b4-5248-83ee-b72b-cd5a516a45a1
- Gemini: **Auto** (Deep Research unusable for long briefs in this session).
  Chat: https://gemini.google.com/app/affd9651fdbd4dfc
- Claude: not asked this round (free limit resets 15:05 NPT 2026-12-04).

Honesty note: as in the improvement round, the two answers are again very
similar (same risk table, same schedule, same reset time). Treat as ONE
consensus view. Gemini's answer contained stray page artefacts ("Fastero",
"Maborak Technologies") that are not part of its advice.

## Consensus

1. **One pool, one chain.** The remaining 22 epochs cost ~60.5 GPU-hours —
   almost exactly one week of the combined 60 h/week. There is no spare
   capacity for heavy parallel training. Protect the chain above all.
2. **Alternate epochs between the accounts** (odd epochs on one, even on
   the other). The second account also runs the small jobs in the gaps:
   SraVaani teacher baseline (~2–3 h), phone-eval scoring (~0.5 h per
   checkpoint, batched), corpus sharding (~1 h).
3. **CPU work never touches GPU quota:** KenLM build, eval-set generation,
   corpus text prep. Do it in parallel with training.
4. **Risks of alternating, with mitigations:**
   - Checkpoint transfer (top risk): versioned outputs only; a manifest
     with epoch, step, CERs and sha256 next to every checkpoint; verify
     before resuming; keep the last two checkpoints.
   - Code drift: one canonical code source for both accounts (for us: the
     GitHub repo — every run imports the same repo file; already our rule).
   - Quota timing: Kaggle resets weekly quota Saturday 00:00 UTC
     (05:45 NPT) per the sources ChatGPT cited; check quota before every
     launch; mid-epoch checkpoints already exist (every 1,000 steps).
5. **Schedule:** Week 1 (Dec 5–11) runs epochs ~3–20/21 plus the teacher
   baseline and evals. Week 2 (Dec 12–18) finishes epochs 21–24 with the
   curated cooldown — **training done around Dec 13–15** — leaving most of
   week 2 for evaluation, KenLM tuning and error analysis.
6. **Do NOT in parallel:** multi-epoch ablations, second seeds, parallel
   training branches, uncoordinated notebook edits, unbatched evals,
   idle interactive GPU sessions.

## The one disagreement — telephony A/B pilot

ChatGPT ranks a matched A/B pilot #1 (2 epochs with telephony aug vs
2 without, ~5.5 GPU-h, from the epoch-2 checkpoint). Gemini says a full
A/B is too expensive; at most a 1–2 h sanity probe, because the main
chain itself shows clean vs phone behaviour from epoch 3 onward.

**Decision: follow Gemini.** Epoch 3 runs WITH telephony augmentation and
is scored on both the clean and the phone-degraded eval sets. That is the
same measurement the A/B would give, one epoch later, for free. If epoch
3's clean CER regresses badly while phone CER improves sharply, we
revisit the 50% probability with real numbers in hand.

## Adopted into the build (2026-12-04)

- NB11 now writes `ckpt/manifest.json` at every checkpoint save
  (file, true epoch, step, best CER, sha256 prefix, bytes) — the
  cross-account verification step both reviewers asked for.
- Epoch launches alternate accounts once account 2 is verified; quota is
  checked before every launch (already our rule).
- Teacher baseline and phone-eval scoring run on whichever account has
  free hours, batched where possible.
