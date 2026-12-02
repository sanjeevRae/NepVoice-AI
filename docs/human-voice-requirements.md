# Human-voice requirements (Meena, 2026-12-02)

The NepVoice voice must sound human, not robotic. Required natural features:
- Fillers and hesitations where a human would naturally pause: "hmmm", "umm", "ehhh", "laaa" (Nepali: हम्म, अँ, ए, ल).
- Natural pauses: before answering, before giving a number or price, while "checking" something (tool calls), between thoughts.
- No overuse: fillers at natural decision points only. A filler in every sentence sounds fake in the opposite direction.

## How it will be built
1. Brain layer (text): the response generator inserts fillers and pause markers at natural points (answer start, pre-number, pre-tool-call, topic change). Deterministic rules around tool calls + LLM instruction for the rest. Frequency capped.
2. Mouth layer (TTS): fillers are written in the text the TTS speaks, so the cloned voice (Sarita sample) renders them in her voice. Pauses via punctuation and explicit break markers if the TTS honours them. Must be verified by listening tests in Phase E: does PAWP/Swar pronounce Devanagari fillers naturally, or do they come out spelled/ robotic? If spelled out, fall back to recorded real filler clips from the voice sample, spliced at pause points.
3. The voice sample itself: Sarita source recording is 3 min 42 s, so real filler moments can be harvested from it as genuine clips if synthesis sounds wrong.

## Acceptance test (Phase E)
- Listening panel: 10 generated replies with fillers vs 10 without, rated blind for naturalness.
- Filler rate target: roughly 1 per 2-4 sentences in casual replies, near zero in formal confirmations (numbers, addresses read back cleanly, no fillers inside a phone number or price).

## Refinements (ChatGPT Thinking review, 2026-12-02, 9.0/10)
- Conversational fillers and waiting sounds are separate systems with separate triggers and limits.
- A policy engine decides; the LLM only hints. Protected spans come from structured business data.
- Frequency: 2-4 per minute, ceiling 5, cooldown 8-12 s, max 1 per ordinary turn.
- Waiting sound only after 500-800 ms of tool delay, once per lookup, instantly cancellable.
- Pauses are scheduled ranges (phrase 80-160 ms, clause 150-280 ms, sentence 250-450 ms), never one fixed value.
- Every filler must pass a pronunciation test on the real cloned voice; fallback order: TTS -> recorded clip -> SSML/phoneme -> silence.
- Release gates: >=70% blind preference over no-filler baseline, naturalness >=4.0/5, annoyance <=2.0/5, zero protected-span errors, plus a 30-question repetition test.

## Refinements (Gemini review, 2026-12-02, 7.5/10)
- Cooldown: at least 2 turns or 15-20 s between fillers; fillers in ~15-25% of turns only.
- No fillers in short turns, greetings, or closings. Nepali fillers in Nepali clauses, neutral hums in English ones.
- Filler tests are done at phone bandwidth (8 kHz). Clips are loudness-matched with 10-20 ms crossfades; seam quality is a release gate.
