# NepVoice AI - Plan Brief for Review

## Mission
Build our own lightweight, open-source-based Nepali-English voice-to-voice AI.
Understands and speaks Nepali, English, and natural Nepali-English code-mixed
speech, including telephone-quality audio. Behaves like Gemini Live from the
caller's side, but runs locally with NO external inference APIs (no Gemini,
OpenAI, Groq or ElevenLabs APIs in the final system).

## Hard constraints
- Production target: Ubuntu, 2 vCPU, 8 GB RAM, NO GPU, one simultaneous
  phone call. No VPS exists yet, so benchmarks run under simulated limits.
- Training: free Kaggle T4x2 notebooks only (30 hrs/week GPU quota).
- Commercial product: training weights may only use commercial-safe
  licences (CC0, CC BY, CC BY-SA, MIT, Apache 2.0). CC BY-NC material is
  benchmark-only.
- Voice cloning only from a 20-30 second sample with the speaker's
  authorisation. No impersonation.

## Architecture (cascade, streaming)
1. Ears (ASR): bilingual streaming student (Conformer CTC/RNNT), sizes to
   compare 120M / 80M / 60M, INT8 ONNX on CPU. Output must preserve
   code-switching: Nepali in Devanagari, English in Latin script.
2. Brain: Qwen3-0.6B (real size 752M params) Q4 GGUF via llama.cpp, LoRA
   fine-tune, 512-1024 token context, plus a deterministic business tool
   layer so simple actions never depend on LLM reasoning.
3. Mouth (TTS): PAWP-TTS 1.5M fixed voice on CPU (ONNX, 24 kHz); Swar
   voice cloning on a separate GPU worker when available.
4. Runtime: Node.js/TypeScript gateway, WebSocket streaming, Silero VAD,
   barge-in, OpenLine Android phone for real SIM calls (later phase).

## Verified Phase 1 findings (from primary sources, 2026-12-01)
- SraVaani-0.5-live (~430M streaming FastConformer CTC, MIT): gated on
  Hugging Face, fine-tuning checkpoints behind a separate request, and
  its pretrained tokenizer does not support digits or several symbols.
  Published Nepali streaming WER 39-45%. A Nov 2026 paper fine-tuned a
  449M SraVaani-family model on 172.8 h to 16.3% test WER.
- Kriti Telephony (119M, MIT, phone-domain): Nepali-ONLY decoder graph.
  English comes out transliterated into Devanagari. It cannot be the
  bilingual recogniser; telephone baseline only. NepTel WER ~32.5.
- Qwen3-0.6B / 1.7B: Apache 2.0, ungated. Real totals 752M / 2.03B params.
- Swar (F5-TTS based): code MIT, weights CC BY-SA 4.0, checkpoints
  1.35 GB. No documented CPU path; only GPU (T4 Colab / ZeroGPU)
  documented. Its optional English F5-TTS route uses CC BY-NC weights
  and must stay off commercially.
- PAWP-TTS 1.5M: 1.49M params, 5.98 MB, ONNX, CC BY 4.0 weights, 24 kHz,
  explicitly NO voice cloning, and no listening/MOS test has been run.
- Data: OpenSLR SLR54 (CC BY-SA, ~157k utterances), FLEURS ne+en
  (CC BY 4.0), Common Voice Nepali (CC0, only ~1.4 validated hours).
  nepali-cs-asr v2 (58 h code-switch) is CC BY-NC; its v1 revision was
  CC BY 4.0 but has speaker overlap and mostly machine "silver" labels
  (only 777 human-verified rows).

## Draft phases
1. Research and baselines (in progress)
2. Data preparation (target pilot 20-30 h, serious target 100-170 h;
   roughly 30-40% mixed, 30-40% Nepali, 20-30% English)
3. ASR training: fine-tune teacher, then distil students
4. ASR optimisation: INT8, streaming, CPU benchmarks
5. Brain: Qwen3 LoRA + tool layer
6. Voice: PAWP integration, Swar cloning, enrolment system
7. Full pipeline over WebSockets with barge-in
8. Low-end optimisation on the real 2-core target
9. Real NTC/Ncell telephone tests
10. Release: weights, model cards, benchmarks, install guide

## Quality targets (goals, not promises)
Clean Nepali WER under 15-20%, clean English under 10-15%, code-mixed
under 20-23%, telephone code-mixed under 25-30%. ASR real-time factor
under 0.5. End-to-end first-audio under 3-4 s on the target box.

## Questions for the reviewer
1. What is wrong with this plan? Where will it fail first?
2. What better ideas do you have within the same constraints? Especially:
   ASR student architecture and training recipe, solving the digits /
   tokenizer problem, getting code-mixed training data legally, making
   Swar-class TTS usable, and squeezing latency on 2 CPU cores.
3. What should the order of work be? What should we cut or postpone?
4. Give a score out of 10 and a verdict: proceed, proceed with changes,
   or rethink.
