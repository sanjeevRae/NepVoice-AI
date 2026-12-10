# Sunna v5 — improvement round plan (approved by Meena 2026-12-10)

Goal: lift Sunna's weak spots without losing its strengths.
Baseline (v4, epoch 18): OpenSLR test WER 25.23% seen / 33.14% unseen,
FLEURS WER 69.80%, code-switch WER 51.1% (beam+LM), RTF 0.027.

## Rules

- v5 ships ONLY if it beats v4 on the same tests (NB21 suite + NB17 beam
  eval + NB12 phone eval). Measured evidence decides, as always.
- NepVoice Dec 18 hosting ships with v4 Sunna regardless; v5 swaps in
  when proven.
- All new data must be commercial-safe (CC0 / CC BY / CC BY-SA / MIT /
  Apache) and recorded here with its licence.

## Levers, in order

1. **New Nepali data, more styles**
   - FLEURS train split (ne_np) — CC BY 4.0, verified 2026-12-10. Train
     split only; the test split stays a pure exam.
   - Common Voice Nepali — CC0 (verify at download time); validated
     clips only.
   - Mix with the existing SLR54 + LibriSpeech + code-switch corpora so
     home-ground accuracy does not regress.
2. **Teacher pseudo-labels (the planned last stage)**
   - Official MIT SraVaani-1.0 base as teacher, pure Nepali only.
   - Script handling per NB09 measurement (teacher writes ~41%
     Devanagari raw): filter/normalise before any label is used.
   - Agreement filtering: keep only labels the teacher and v4 Sunna
     roughly agree on, plus a confidence cut.
3. **Stronger language model**
   - More Nepali text into the ARPA LM; re-tune alpha/beta on the same
     beam eval before adopting.

## Training approach

- CONTINUE TRAINING the current v4 (Meena's final decision 2026-12-10,
  after weighing fresh-vs-continue: "improve my current v4 without
  using other models"). Start from epoch-18 best.pt at a reduced
  learning rate on the combined old + new mix. Sunna's weights only
  ever come from Sunna.
- NO OTHER MODELS anywhere in the improvement: no teacher pseudo-labels
  (the SraVaani stage is CANCELLED). Unlabeled audio (podcasts, Meena's
  clips) is labeled by Sunna ITSELF (self-training): greedy decode vs
  beam+LM decode must agree closely or the clip is dropped. Any exact
  text Meena supplies for his recordings overrides self-labels.
- V4's epoch-18 checkpoint stays preserved; the improved model ships
  only if it beats v4 on the same gates. 2026-12-18 hosting ships v4
  regardless.
- Same eval gates as v4: NB21 suite, NB17 beam/LM, NB12 phone, features
  golden check after any service change.

## Fuel

- Kaggle GPU quota across the three working accounts; Saturday 05:45 NPT
  weekly reset. Data prep is CPU work and starts immediately.

## Addendum 2026-12-10 — Meena's sourced list, vetted

Meena supplied a researched dataset list (via his AI tools). Vetting
against the commercial-safe licence rule:

**Meena-supplied (vetted 2026-12-10)**
- 7 Nepali podcast videos (YouTube) - licence verified PER VIDEO from
  page metadata: all 7 carry "Creative Commons Attribution license
  (reuse allowed)". ~9h49m of two-speaker conversational Nepali
  (Dream Business: CA Suraj Dhakal x6, THL Music x1). Audio in
  data-intake/podcasts-cc/ with attribution recorded. Feeds the
  teacher pseudo-label stage.

**Checked and rejected (2026-12-10)**
- OpenSLR SLR143 (Nepali TTS data, male+female) - licence is
  CC BY-NC-SA 4.0, non-commercial. Fails the commercial-safe rule.

**Already in use**
- KU Nepali-English Code-Switched (MIT) — this is the NB14 corpus,
  already trained on (10,000 train + 300 held out).
- OpenSLR SLR54 (CC BY-SA 4.0) — the v4 main Nepali corpus.
- FLEURS Nepali — CC BY 4.0 verified 2026-12-10; train split prepping
  in NB26.
- Common Voice Nepali (CC0) — already planned.

**Accepted, new**
- NepTel v0.2 (31.5 min, real Nepali support calls, human-reviewed
  transcripts) — EVALUATION ONLY per its documentation. Becomes our
  real-telephone test set. Never trained on.
- Open Yap 1K public sample (8.92 h, CC BY 4.0) — English conversational
  training. App-recorded dual channel, not true PSTN; still useful.
- DataHive English Conversations sample (5 h, CC BY 4.0) — same role.

**Rejected (licence)**
- Nepali-CS ASR lectures (CC BY-NC 4.0), UniData (NC-ND),
  ASR-ETeleCSC (CC BY-NC-ND), AxonData samples (NC) — non-commercial
  terms bar product training.
- Fisher / CALLHOME / Switchboard — LDC paid licence; not held.

**Verify before any use**
- Nepali-English Podcasts (15.45 h) — licence unstated.
- Nepali-English Technical Interviews (639 clips, Apache 2.0 metadata)
  and Nepali ASR Community Data — small; verify cards and provenance.
- AppTek Call-Center Dialogues (CC BY-SA 4.0 metadata, role-played,
  128.6 h claimed) — verify the claim and the licence on the card.
- InfoBay Nepali Call Center (229,645 h claimed) — vendor claim,
  unverified; no action without proof and terms.
