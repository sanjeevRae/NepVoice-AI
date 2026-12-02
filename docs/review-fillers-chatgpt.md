# ChatGPT (Thinking) review: human-filler design (2026-12-02)
Mode: Thinking, existing signed-in session (cloud Env 1). Score: **9.0/10 for the hybrid approach** (fillers in text + deterministic rules + recorded-clip fallback). Chat: https://chatgpt.com/c/6b10042c-20f4-83ec-b1c0-617f61533408

## Adopted into docs/human-voice-requirements.md
- Separate CONVERSATIONAL fillers (thinking/acknowledgement/transition) from WAITING sounds (system still working). Different triggers, limits, rendering paths.
- A policy engine has final authority: LLM only suggests a filler hint + structured entities. Protected spans (price, phone, name, date, OTP, order ID, address, confirmations) come from business logic, never regex alone. Fillers only at segment boundaries, never inside a span, never between a number and its unit.
- Frequency: start 2-4 fillers/minute of assistant speech, hard ceiling 5/min; cooldown 8-12 s; max 1 per ordinary turn; none for short (<2 s) replies except natural acknowledgement; none in confirmations, emergencies, disclaimers.
- Waiting sound during tool calls only after a 500-800 ms threshold, at most one per lookup, cancelled the moment the answer is ready, never overlapping speech.
- Pause scheduler with ranges, not fixed values: phrase 80-160 ms, clause 150-280 ms, sentence 250-450 ms, emphasis 200-350 ms.
- Filler pronunciation test set (F01-F10) run on the actual cloned voice before any filler ships; native listeners judge without seeing text.
- Fallback hierarchy per filler: tested TTS pronunciation -> recorded Sarita clip -> SSML/phoneme if verified -> silence. An awkward filler is worse than none.
- Clip library targets: acknowledgement x3, thinking x3, hesitation x2, transition x2, breath x2. Extract only genuine occurrences with context; never manufacture fillers by cutting syllables from words. If the 3:42 sample lacks clean examples, record a dedicated filler session (optional extra 10-15 min natural conversation from Sarita would strengthen both the clip library and cloning).
- Blind test: 4 versions (none / LLM / rules / hybrid) x 20 scenarios, 12-20 native listeners. Gates: >=70% prefer hybrid over baseline, naturalness >=4.0/5, annoyance <=2.0/5, ZERO protected-span errors. Plus a 30-consecutive-question repetition test.
- Renderer must be interruptible: filler and TTS playback are cancellable segments (barge-in).
