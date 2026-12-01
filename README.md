# NepVoice AI

Lightweight Nepali-English voice-to-voice AI. An open-source cascade that
understands and speaks Nepali, English, and natural Nepali-English mixed
speech, built to run on inexpensive CPU hardware.

## Architecture

- **Ears (ASR):** bilingual streaming student model distilled from
  SraVaani-family teachers, with Kriti Telephony as the telephone-domain
  baseline. Output preserves code-switching: Nepali in Devanagari, English
  in Latin script.
- **Brain (LLM):** Qwen3-0.6B, Q4 GGUF via llama.cpp, LoRA fine-tuned for
  Nepali-English conversation and structured tool calls. Business actions
  run through a deterministic, validated tool layer, not the LLM directly.
- **Mouth (TTS):** PAWP-TTS 1.5M (fixed voice, CPU, ONNX) locally, and
  Swar (voice cloning from a 20-30 second authorised sample) on a GPU
  worker when available.

No external inference APIs in the final system.

## Target deployment

- Ubuntu, 2 vCPU, 8 GB RAM, no GPU, one simultaneous phone call
- End-to-end latency goal: under 3-4 seconds to first audible response
  (measured, median and p95 reported separately)

## Status

Phase 1: research and baselines. See `docs/research-verification.md` for
the verified model, licence and dataset report, and `docs/SPEC.md` for
the full project specification.

## Licences

Model and dataset licences are tracked per component in
`docs/research-verification.md`. Non-commercial (CC BY-NC) material is
benchmark-only and never ships in the product.
