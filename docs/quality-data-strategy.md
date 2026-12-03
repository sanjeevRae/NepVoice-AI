# Quality-data strategy (Meena directive, 2026-12-02)

Directive: "train it with more quality data instead of quantity data - I want my model to perform better yet lightweight."

## Rules of engagement
1. The current full run (notebook 04) is NOT stopped. It finishes as the BASELINE. The quality model must beat it on the unchanged test set or it is not adopted.
2. Val and test manifests stay EXACTLY as they are. Same judge for both models.
3. Same 41.8M Conformer CTC architecture. Lightweight is a hard constraint; the model does not grow.
4. Same epoch budget (20 planned).
5. Curation stats are reported BEFORE any training on the subset.

## Curation filters (notebook 05)
- Duration 1-15 s.
- Speaking rate: characters/second inside a sane band (NE 2-35, EN 5-45); outliers are usually misaligned or mislabelled.
- Script sanity: NE rows >= 80% Devanagari letters; EN rows >= 90% Latin letters; empty/garbage dropped.
- Audio sanity: RMS energy floor (near-silent dropped); clipped files dropped (>0.1% samples at full scale).
- Dedupe: duplicate (speaker, normalised transcript) rows dropped.
- Speaker balance: cap 400 utterances per speaker.
- Source preference: LibriSpeech train-clean only (already the case; train-other is never used).

## Training decision: from scratch on the curated set
Chosen over initialising from the baseline checkpoint. Reason: the comparison must isolate the data effect. A checkpoint-initialised run mixes both effects and could inherit alignments learned from the noisy rows we just removed. The baseline checkpoint stays as the fallback and as the adoption bar. If the curated set turns out very small (< 40% of the corpus), this decision gets revisited and Meena is told why.

## Adoption gate
Compare NE CER and EN CER on the unchanged test manifests (SLR54 test 7,853 + FLEURS/LibriSpeech EN eval as in run 1 reporting). Adopt the quality model only if it beats the baseline on Nepali CER without a material English regression. Otherwise keep the baseline and report the numbers honestly.

## Update 2026-12-04 — superseded by the cooldown swap
The three-AI plan review (docs/review-plan-round-2026-12-04.md) unanimously judged a full from-scratch quality run low value: curation removed only 4,297 rows (3.0%), so a second ~26 GPU-hour run would mostly measure seed noise. Meena chose the alternative: the main recipe v4 run (notebook 11) trains on full data and switches NE items to the curated subset from epoch 8 (CURATED_FROM_EPOCH, LR cooldown zone). Notebook 07 stays built but on hold; the adoption-gate A/B above no longer applies. Rules 2 (unchanged val/test) still holds for all comparisons.
