# Code-switched corpus — verified 2026-12-04

Dataset: DOAIxILPRL-KU/nepali-english-codeswitched (Hugging Face, commit 34f8fdc).
Access: gated agreement accepted on Meena's HF account (Suuudip) 2026-12-04; access granted.

Verified from the dataset page + raw metadata CSV:
- Licence: MIT (card + README frontmatter).
- Train: audios/ + metadata_cycle1.csv — 10,000 clips (audio_00001..audio_10000), CSV 3.82 MB.
- Eval: eval_audios/ + metadata_cycle2.csv — 300 clips (audio_10001..audio_10300).
- Columns: file_name, transcription (2 columns; an initially richer viewer schema was a rendering artefact — the raw CSV is authoritative).
- Audio: PCM 16-bit, 16 kHz mono (card). Repo total 22.5 GB (audio 21.9 GB + eval 651 MB); the card's "~14 GB" understates it.
- Transcripts confirmed intra-sentential code-switching: Devanagari Nepali with Latin English words inline (academy, cricket, coaching, certificate, financial, dream, private sector...). First rows are natural spoken Nepali interviews, fillers included.
- No total hours stated on the card. File size implies LONG clips (~2 MB ≈ ~60 s at 16 kHz/16-bit mono): NB14's verify cell measures real durations on a sample before sharding. Training uses <=15 s utterances, so long clips will need segmentation or a duration filter at mix time — decide from NB14's measurements.
- Plan: NB14 shards it (needs HF_TOKEN Kaggle secret on the running account); mix 10-15% into NB11 from epoch 4-5; the 300 eval clips become the held-out code-switched eval set.
