# Open-Call integration contract

Decision (Meena, 2026-12-04, Open-Call chat): Open-Call drops Gemini as its
voice engine and uses NepVoice AI instead. Meena will buy the phone and
install OpenLine, and host NepVoice AI on the VPS. Full spec lives in the
Open-Call repo: `docs/NEPVOICE-INTEGRATION.md`. This file records the
contract and how it maps onto the NepVoice design.

## The split

- **Open-Call owns the call layer:** phone / OpenLine connection, business
  knowledge base and its grounding rule (KB miss = hand off, never invent),
  business tools, customer memory, call guardrails.
- **NepVoice owns the voice stages:** ears (ASR), grounded reply (Brain),
  mouth (TTS). NepVoice must be callable stage by stage as a local service,
  not only as one black-box audio-in-audio-out pipe.

## Contract

| Endpoint | In | Out |
|---|---|---|
| `GET /health` | — | `{ ok: true }` |
| `POST /transcribe` | raw 16 kHz mono PCM (s16le) | `{ text }` |
| `POST /respond` | `{ text, context: { kbContext } }` | `{ text }` |
| `POST /synthesize` | `{ text }` | raw 24 kHz mono PCM (s16le) |

Service rules: resident process, models loaded once (no per-request
reloads), one call at a time is fine, each stage as fast as the 2 vCPU /
8 GB target allows. Per-stage latency is measured against the call budget
in Open-Call Phase 0.

## Mapping to NepVoice stages

- `/transcribe` = Ears. Conformer CTC ASR (ONNX). 16 kHz in is the model's
  native rate. No change needed.
- `/respond` = Brain. Qwen3-0.6B via llama.cpp. Must answer ONLY from the
  provided `kbContext`; replies short (1–2 sentences). This matches the
  Brain's existing never-invent rule.
- `/synthesize` = Mouth. PAWP-TTS is natively 24 kHz, so the contract's
  output rate needs no resampling on the CPU path. (Swar cloning is a GPU
  worker and is not on the VPS path.)

## Design notes

1. **KB and tools live in Open-Call.** NepVoice's `src/brain/tools.py`
   catalogue stays a local test fixture. In production, `/respond` grounds
   on the `kbContext` Open-Call passes in, and nothing else.
2. **Fillers stay inside NepVoice.** The filler policy engine applies at
   the respond/synthesize stage. Protected spans (prices, numbers, names,
   dates) never get fillers; entities in `kbContext` count as protected.
3. **Telephone bandwidth.** Calls are 8 kHz at the phone; the contract
   takes 16 kHz PCM in, so upsampling happens on the Open-Call side.
   Upsampled speech has no content above 4 kHz, which the ASR has not seen
   in training. That gap is already tracked: phone-degraded (8 kHz) eval
   copies of the test sets, and telephone augmentation is one of the data
   options under review.

## Conflict check (2026-12-04)

No conflicts with the NepVoice design. Sample rates match the models'
native rates, the grounding rule matches the Brain design, and the
resident-service shape matches the Phase D deployment plan.
