# Gemini (Auto, guest) review: human-filler design (2026-12-02)
Score: **7.5/10** for the same hybrid approach. Chat: https://gemini.google.com/app/c115e573663452c0
Agrees with ChatGPT (9.0/10) on: hybrid layers, deterministic gating, never-zones, recorded clips as primary fallback, blind A/B testing.
Held back from 9+ for two named risks: (1) seam/prosody mismatch when splicing recorded clips into cloned TTS over telephony audio; (2) phrasing, pacing and question cadence matter more than fillers themselves.

## Adopted additions
- Cooldown also counted in turns: >= 2 turns or 15-20 s between fillers; fillers in roughly 15-25% of turns.
- No fillers in short turns (< 8-10 words), none in greetings or routine closings.
- Language matching: Nepali fillers inside Nepali clauses, neutral hums inside English clauses.
- All filler listening tests at PHONE bandwidth (8 kHz simulation), not studio headphones; probe set 20-30 utterances x multiple seeds.
- Clip engineering spec: loudness normalised to TTS output, DC offset trimmed, 10-20 ms equal-power crossfade, room-tone matched. Seam clicks are a named release risk with a listening check.
- Ship rule: treatment beats baseline on naturalness AND annoyance/artifact rate < 10-15% AND zero comprehension drop on numbers/confirmations.
