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

- Continue from the v4 epoch-18 `best.pt` at a reduced learning rate on
  the combined old + new mix (cheaper than a fresh run, keeps proven
  behaviour). Fall back to a fresh v5 recipe only if fine-tuning stalls.
- Same eval gates as v4: NB21 suite, NB17 beam/LM, NB12 phone, features
  golden check after any service change.

## Fuel

- Kaggle GPU quota across the three working accounts; Saturday 05:45 NPT
  weekly reset. Data prep is CPU work and starts immediately.
