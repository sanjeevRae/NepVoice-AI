# Filler clip harvesting - first attempt (2026-12-03)
Method tried: faster-whisper (base) word timestamps on sarita.mp3, flag filler tokens (हम्म, अँ, ए, ल, hmm, umm...).
Result: **0 candidates.** Whisper normalises fillers out of its transcript, and its Nepali script output is unreliable (known from intake). ASR transcripts are the wrong tool for filler spotting.
Phase E plan instead: energy/pause segmentation of the recording + human listening pass to mark genuine filler clips by ear, then the clip engineering spec (loudness match, 10-20 ms crossfades) from docs/human-voice-requirements.md.
