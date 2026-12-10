# Sunna — Nepali + English ASR (Conformer-CTC)

**Sunna** is a bilingual automatic speech recognition model for **Nepali
(Devanagari) and English**, with code-switching preserved as spoken. It was
designed and trained **from scratch** by Chitra Tech (Kathmandu, Nepal) as
the listening engine of the NepVoice AI voice-to-voice system. "Sunna" comes
from the Nepali word *sunnu* — to listen.

- Architecture: 12-block Conformer encoder (d384, depthwise kernel 15, 4x
  subsampling) with a CTC head
- Parameters: 45.2M
- Vocabulary: 127 characters (Devanagari + Latin + punctuation)
- Input: 16 kHz mono speech; log-mel features with per-utterance CMVN
- Output: text — Nepali in Devanagari, English in Latin script, mixed as spoken
- Deploy format: FP32 ONNX (measured RTF 0.027 on CPU); optional ARPA
  language model for beam decoding (alpha 0.6, beta 1.5)

## Measured results (epoch-18 checkpoint, 2026-12-09)

| Test | CER | WER |
| --- | --- | --- |
| Nepali validation (greedy) | 0.0677 | 0.2634 |
| English validation (greedy) | 0.0856 | 0.2710 |
| Nepali (beam + LM) | 0.0557 | 0.2020 |
| English (beam + LM) | 0.0789 | 0.2188 |
| Code-switched, held out (beam + LM) | 0.2312 | 0.5110 |
| Nepali, telephone-degraded | 0.0783 | — |
| English, telephone-degraded | 0.0881 | — |
| FLEURS Nepali (out of domain) | 0.2974 | 0.6980 |

Full records: `benchmarks/results/` in the NepVoice-AI repository.

## Training data (all commercial-safe licences)

- Nepali: OpenSLR SLR54 (CC BY 4.0), speaker-disjoint splits
- English: LibriSpeech (CC BY 4.0)
- Code-switched: DOAIxILPRL-KU/nepali-english-codeswitched (MIT)

## Limitations

- Code-switched speech is weaker than single-language speech (CER 0.2312).
- Formal, out-of-domain speech (e.g. FLEURS) is weaker (CER 0.2974).
- The raw model can emit a stray character on non-speech input; the
  NepVoice service wraps it with an energy/spectral speech gate. Keep a
  similar gate in production use.

## Files for release

- `model.onnx` + `model.onnx.data` (FP32 ONNX export)
- `vocab.json`
- `lm.arpa` (beam-decoding language model)

## Licence

To be set by the owner (Chitra Tech) at publication.
