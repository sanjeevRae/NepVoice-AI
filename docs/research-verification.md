# NepVoice AI — Phase 1 Research Verification Report

Verified: 2026-12-01. Sources: Hugging Face model/dataset cards and the HF API
(license, gated status, revision SHA, exact file sizes, safetensors parameter
totals), GitHub repositories, arXiv, OpenSLR, and Mozilla Data Collective.
No WER, speed, or hardware figure is reported here unless the cited source
states it. File sizes and parameter totals marked "HF API" were read from
`https://huggingface.co/api/models/<repo>?blobs=true` on the date above.

## Summary of contradictions / corrections to the starting assumptions

1. **SraVaani-0.5-live is gated on HF** (`gated: "auto"` per HF API), needs
   `trust_remote_code=True`, and its fine-tuning checkpoints are behind a
   separate access request. It is not a plain ungated download.
2. **SraVaani size discrepancy:** the live card says "~430M-param" base; the
   code-mixed adaptation paper (arXiv:2611.13512) describes SraVaani as a
   **449M-parameter** model. These are probably the full model vs. the
   streaming export, but the sources do not reconcile the two numbers.
3. **SraVaani's pretrained tokenizer does not support digits or several common
   symbols** (arXiv:2611.13512). This directly affects the numbers/dates
   requirement and must be handled in adaptation, as that paper did.
4. **Kriti does NOT output English in Latin script.** Its inference graph is
   Nepali-only: a Nepali RNNT head (256 subword tokens + blank). English
   loanwords come out in Devanagari transliteration. It cannot be the final
   bilingual recognizer without a new decoder/vocabulary.
5. **Kriti Telephony WER 32.38 is the old (v1-era) number.** Current v2 card:
   **32.49 (beam 4) / 33.09 (greedy)** on NepTel 0.2 (78 segments), and the
   benchmark itself has grown vs. the "three-call" v0.1-era description.
6. **Qwen3-0.6B is actually 751,632,384 parameters** (0.75B; 0.44B
   non-embedding), and **Qwen3-1.7B is actually 2,031,739,904** (2.03B; 1.4B
   non-embedding), per HF safetensors metadata. Budget RAM from the real
   totals, not the marketing names.
7. **PAWP parameter count differs slightly by source:** card/paper say
   1,490,390; HF safetensors metadata totals 1,490,358 (difference of 32).
   Immaterial, but noted.
8. **Swar's optional English-only F5-TTS v1 route uses CC-BY-NC weights**
   (demo use only) per the Swar pipeline source. The main checkpoints are
   CC BY-SA 4.0, but that auxiliary route must not be used commercially.
9. **nepali-cs-asr license changed between revisions:** v1 was **CC BY 4.0**,
   current v2 is **CC BY-NC 4.0**. The v1 revision remains loadable by SHA.
   Most labels are machine-generated "silver" labels; only 777 rows were
   human-verified as of 2026-08-03, and 1,615 published clips are listed in
   `excluded_from_training.json` as unusable for training.
10. **Common Voice "~2 hours of Nepali" is the *recorded* figure, not
    validated** (~1.4 validated hours in Nov 2026 statistics), and no
    v27-specific hour count is published on the Mozilla Data Collective
    listing found. Treat the exact CV27 Nepali size as unverified.
11. **The fine-tuned SraVaani-family checkpoint from the code-mixed research
    line is CC BY-NC 4.0 / non-commercial** (see §1.3). Benchmark-only for a
    commercial NepVoice; it cannot ship in the product.
12. `harrrshall/kriti` (the base Kriti card with the exact parameter count) is
    currently **disabled on HF** (`disabled: true` per HF API), and
    `Aarjan/kriti` returns HTTP 401. The usable Kriti artifacts today are the
    `Aarjan/kriti-telephony` .nemo files and the Kriti ONNX export bundled
    inside `Aarjan/swar`.

---

## 1. ARTPARK-IISc/SraVaani-0.5-live (ASR teacher/reference)

Source: https://huggingface.co/ARTPARK-IISc/SraVaani-0.5-live

| Field | Verified value |
|---|---|
| License | **MIT** (card metadata `license: mit`; also stated on the VAANI project site, https://vaani.iisc.ac.in/models) |
| Revision | `29a15303a55673367134eee9e1d18cb1a2dcaabf` (HF API, last modified 2026-08-01) |
| Gated | **Yes — `gated: "auto"`** (HF API). Quick-start code passes an access token. Not private, not disabled. |
| Architecture | Cache-aware streaming **FastConformer encoder (17 layers, d_model 1024, 8× subsampling) + CTC head**. Export keeps only the CTC head of a hybrid TDT-CTC base. |
| Parameters | Card: "~430M-param hybrid TDT-CTC FastConformer" (see contradiction #2 re 449M) |
| Artifact | Single fp16 TorchScript file `model-asr-streaming.fp16.ts`, **898,139,037 bytes** (HF API); card rounds this to "~900 MB". No upstream ONNX export in the repo. |
| Input | **16 kHz mono audio**, any length, streamed chunk-by-chunk; 128-dim log-mel, 25 ms window / 10 ms hop |
| Output | Text transcript; CTC greedy decoding with repeat-collapse and cross-chunk state |
| Tokenizer / script | **5,000-piece SentencePiece BPE (blank id 5000), "multi-script Indic + Latin (code-switch)"**. Card explicitly notes the model may write borrowed English words in Latin script, which can inflate WER against single-script references. |
| Latency modes | One graph, four lookaheads via `att_context_size`: [70,13]=1040 ms, [70,6]=480 ms, [70,1]=80 ms, [70,0]=0 ms |
| Languages | 63 Indian languages/dialects incl. Nepali (scheduled) and English (non-scheduled). Urdu and Kashmiri not supported. |
| Runtime requirements | `torch>=2.0`, `transformers>=4.30`, sentencepiece, soundfile; **`trust_remote_code=True` required**; no NeMo needed for inference |
| Speed claim (source-stated only) | Card: "real-time-safe on CPU, >60× faster than real-time on a single GPU". No CPU model, thread count, or RTF number is given — **do not treat this as a 2-core benchmark**. |
| Paper cited by the card | VAANI, arXiv:2603.28714 (https://arxiv.org/abs/2603.28714) — not 2611.13512 |

Published streaming WER on the card (averages across Vaani/RESPIN/FLEURS/
IndicTTS/CommonVoice/GramVaani/Kathbath/MUCS test sets):

- **Nepali: 45.0% (0 ms) / 42.9% (80 ms) / 40.8% (480 ms) / 39.0% (1040 ms)**;
  non-streaming SraVaani-1.0 column: 31.3%.
- **English: 31.5% / 31.0% / 27.4% / 24.6%** across the same lookaheads;
  SraVaani-1.0 column: 14.8%.

This confirms the assumption "unadapted streaming Nepali WER ≈ 39–45%".

**Fine-tuning access warning (from the card):** "The checkpoints' links and
their access requests' links are provided in the README in the [GitHub] repo,
you can request access, and it will be provided as soon as possible." So the
trainable checkpoints are a **separate gated request**, distinct from the
streaming export above. Plan for an access-request delay.

### 1.2 arXiv:2611.13512 — exists

Source: https://arxiv.org/abs/2611.13512

- Title: *Nepali-English Code-Mixed Speech Recognition: Data Preparation and
  Adaptation of a Speech Foundation Model* — Neupane, Bhetwal, Paudel, Aryal,
  Bashyal. Submitted 10 Nov 2026. Paper license shown on arXiv: CC BY-NC-SA 4.0.
- It adapts **SraVaani, described as a 449M-parameter hybrid TDT-CTC model**,
  on a **172.8-hour** corpus across six Nepali speech domains.
- Results stated in the abstract: full fine-tuning reduces test WER from
  **48.6% to 17.1%**; a 12-epoch run reaches **16.3%** (vs. 16.4% for
  fine-tuned Whisper large-v3-turbo). Freezing the encoder: 25.5%.
  Excluding numeric clips raises numeric-test WER from 14.3% to 21.3%.
- Key tokenizer finding: "Its pretrained tokenizer does not support digits and
  several common symbols." The authors generated Nepali/English readings for
  numbers instead of replacing the tokenizer.

### 1.3 Related fine-tuned checkpoint found (bonus, non-commercial)

Source: https://huggingface.co/ailabpvtltd/indicconformer-nepali-english-codemix-asr

A code-mixed Nepali-English checkpoint from this research line (IndicConformer
base, new 5,000-piece BPE, decoders re-initialised) is released under
**CC BY-NC 4.0**, "Intended for research and non-commercial" use, because part
of its training data (the lecture corpus, §6.4) is NC-licensed. Its training
table is also useful provenance: OpenSLR 54 = CC BY-SA 4.0,
saileshbro/nepali-cs-asr = CC BY-NC 4.0. **Usable as an accuracy benchmark
only — not as a NepVoice product component.**

---

## 2. Kriti family (ASR, telephone baseline)

### 2.1 Aarjan/kriti-telephony

Sources: https://huggingface.co/Aarjan/kriti-telephony and
https://github.com/Naamche-Labs/kriti-telephony

| Field | Verified value |
|---|---|
| License | **MIT** for the model (card + GitHub LICENSE: "MIT for our code; third-party assets credited"). Training data keeps its own licenses (IndicVoices CC BY 4.0, YODAS2 CC BY 3.0, Nepali Parliament DS v2 CC BY 4.0, OpenSLR-54, NepTel refs/scorer CC BY 4.0). |
| Revision | `fb1d34a103cd6f74de2cb64cf161c810349f0de6` (HF API, last modified 2026-11-09). v1 preserved at the `v1` tag. |
| Gated | No (`gated: false`) |
| Parameters | **119M** (card and GitHub README) |
| Architecture | Conformer, hybrid RNNT-CTC in NeMo (`EncDecHybridRNNTCTCBPEModel` lineage from AI4Bharat IndicConformer), per GitHub METHODOLOGY.md |
| Files (HF API) | `kriti_telephony.nemo` **523,182,080 bytes** (AI4Bharat NeMo fork runtime); `kriti_telephony_v2_nemo3.nemo` **478,525,440 bytes** (mainline NeMo 3.0) |
| Input | Phone audio; v2 training used phone-line simulation 300–3400 Hz, **8 kHz**, GSM/G.711/G.726/Opus-NB. Usage example transcribes a WAV with `language_id="ne"`. The card does not state a required input sample rate for inference — the NeMo3 example passes a file directly. |
| Output / script | **Nepali only — see §2.3.** Card `language: [ne]` only. NeMo3 file is described as "same weights reduced to a **plain Nepali RNNT**". |

Published results on the current v2 card (do not mix with v1 numbers):

- NepTel 0.2 (real 8 kHz phone audio, 78 segments / 2,647 words,
  human-corrected references): **32.49% WER beam-4, 33.09% greedy**
  (AI4Bharat fork runtime); NeMo 3.0 runtime: 33.62 greedy / 33.47 beam.
- FLEURS Nepali test (726 sentences, not trained on): v2 **24.77% WER /
  8.81% CER**; base Kriti 24.33 / 8.28.
- Speed (source-stated only): 40.6× real time, **one CPU thread on an Apple
  M5**, batch 1, greedy, NeMo 3.0. This is Apple-silicon single-thread data;
  it does **not** establish performance on a 2-core x86 VPS.
- Card limitation, verbatim in substance: "English loanwords in Devanagari
  spelling variants (for example लिंक / लिङ्क) remain a large share of errors."

### 2.2 Base Kriti — harrrshall/kriti

Source: https://huggingface.co/harrrshall/kriti

- Card headline: "kriti couples a **nepali-only rnnt transcription graph**
  with a 1,025-parameter acoustic terminal-danda head. The released live graph
  contains exactly **119,462,146 parameters**" (transcription graph alone:
  119,461,121).
- Architecture per card: 16 kHz audio → log-mel → Conformer encoder → Nepali
  RNNT → transcript. Weights derive from the MIT-licensed AI4Bharat Nepali
  IndicConformer at pinned revision
  `cd09ba7720f3b17d259f6bfd03e1463bc5ba517d`.
- License MIT; revision `e8b81284af1d345a256c47f029e3630d4e3aa909`;
  `kriti.nemo` 497,766,400 bytes.
- **Access flag: HF API currently reports this repo `disabled: true`**, and
  `Aarjan/kriti` returns HTTP 401 via the API. Do not plan a download route
  through either today; use kriti-telephony or the ONNX copy in Aarjan/swar
  (`kriti_onnx/kriti_ctc.onnx`, 493,060,284 bytes).

### 2.3 Does Kriti output English in Latin script? No.

Three independent primary-source evidences:

1. GitHub METHODOLOGY.md (https://github.com/Naamche-Labs/kriti-telephony):
   Kriti is "multilingual under the hood" (shared encoder, per-language heads
   for 22 Indic languages), but "**Inference for Nepali reduces the model to
   the `ne` head (256 subword tokens plus blank)**".
2. Same document, diagnosis section: telephony references "**transliterate
   [English] to Devanagari** in a particular way; Kriti's output differs" —
   i.e. both reference and model output are Devanagari for loanwords
   ("voice pack", "unlimited" are the examples). It also notes podcast data
   that "keeps English in Latin script" was a *label-style mismatch* that
   hurt training.
3. The Kriti Nepali vocabulary shipped in the Swar repo
   (`kriti_onnx/kriti_ne_vocab.json` in https://huggingface.co/Aarjan/swar):
   the pieces are Devanagari subwords/characters and Devanagari digits
   (१, २, ३ …); no Latin-script English pieces appear.

**Conclusion: the starting assumption's warning is correct and stronger than
stated. Kriti is a Nepali-script recognizer. English words are emitted as
Devanagari transliterations. It is a telephone-domain baseline and a possible
encoder/teacher donor, not a bilingual mixed-script recognizer.**

### 2.4 Where "32.38" came from

GitHub METHODOLOGY.md's shipped-recipe table (v1): Kriti Telephony
**NepTel WER 32.38** / general-Nepali WER 6.28, vs. base Kriti 40.51 / 4.13,
and §6 notes "NepTel is one benchmark, 3 calls, one vendor, one domain" for
that generation. The current HF card (v2, NepTel 0.2, 78 segments) supersedes
it with 32.49 beam / 33.09 greedy. Quote v2 numbers in NepVoice documents.

---

## 3. Qwen3 (Brain)

Sources: https://huggingface.co/Qwen/Qwen3-0.6B and
https://huggingface.co/Qwen/Qwen3-1.7B

| Field | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| License | **Apache 2.0** (card + LICENSE file in repo) | **Apache 2.0** |
| Gated | No (`gated: false`) | No (`gated: false`) |
| Revision | `c1899de289a04d12100db370d81485cdf75e47ca` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Parameters (card) | "0.6B", non-embedding 0.44B | "1.7B", non-embedding 1.4B |
| Parameters (HF safetensors total) | **751,632,384** | **2,031,739,904** |
| Weight files (HF API) | `model.safetensors` 1,503,300,328 bytes | two shards, 3,441,185,608 + 622,329,984 bytes |
| Architecture | Causal LM, 28 layers, GQA 16 Q heads / 8 KV heads | Causal LM, 28 layers (card) |
| Context | **32,768 tokens** (card). NepVoice's planned 512–1,024-token operating context is a runtime choice, well inside this. | 32,768 tokens (card) |
| Languages | "Support of 100+ languages and dialects", multilingual instruction following (card) | Same family claims |
| Modes | Thinking / non-thinking switchable in one model (`enable_thinking`); card lists llama.cpp, Ollama, LMStudio, MLX-LM, KTransformers, vLLM, SGLang as supported runtimes | Same |

No Nepali-specific quality claim is made on either card. Nepali ability must
be benchmarked by NepVoice, as the project spec already requires.

Related find: Naamche Labs publishes a Nepali-repaired Qwen3 tokenizer
(https://huggingface.co/Aarjan/Qwen3-Nepali-Repaired-Tokenizer-32k,
Apache-2.0, tokenizer only, no weights) whose card argues the stock Qwen3
pre-tokenizer splits Devanagari combining marks badly. Worth a Phase 5
evaluation ticket; not verified beyond its own card here.

---

## 4. Swar (custom-voice TTS)

Sources: https://huggingface.co/Aarjan/swar and
https://github.com/Naamche-Labs/swar (the GitHub API reports this repo now
resolves under `arjanchaudharyy/swar`; the Naamche-Labs URL still serves the
README used here)

| Field | Verified value |
|---|---|
| Code license | **MIT** (GitHub LICENSE; README: "Code: MIT") |
| Weights license | **CC BY-SA 4.0** (HF card `license: cc-by-sa-4.0`; GitHub README: "Weights: CC BY-SA 4.0 (see the model card on Hugging Face)"). Card explains why: fine-tuning data includes CC BY-SA corpora (OpenSLR 43/54). |
| Revision | `8ca6f1bbc9da567d92158822e24673c2084e7e86` (HF API); whole repo 3.21 GB |
| Gated | No (`gated: false`) |
| Architecture | **F5-TTS Base**, EMA weights, initialised from ai4bharat/IndicF5 (MIT); character vocab in `vocab.txt` (IndicF5) |
| Checkpoints (HF API sizes) | `podvoices_ema.pt` **1,348,550,683 bytes**; `swar_v6_ema.pt` **1,348,549,567 bytes** (≈1.35 GB each, as assumed) |
| Reference input | **20–30 seconds** of one speaker (a WhatsApp voice note is explicitly said to be enough). The bundled autoclone pipeline accepts clips of 10 s to 5 min each, decodes them to **24 kHz mono**, segments at pauses, single-speaker filtering, automatic transcription (Kriti among the recognisers). |
| Output | Speech in the reference voice; pipeline sample rate constant `SR = 24000` in `app/pipeline/autoclone.py` (HF repo). Reads Nepali, English, and mixed text. |
| Preset voices | Maya (female) and Aarav (male) in `presets/`, "built only from model-made audio" |

Checkpoint routing — assumption confirmed, with a precise rule:

- `podvoices_ema.pt`: **the default**; every headline result is this file.
  Nepali and Nepali-with-English.
- `swar_v6_ema.pt`: trained further with **96 h of English (LibriTTS-R)**.
  HF card: mixed Nepali-English CER **5.24% vs 5.6%** for the default, but
  pure Nepali is weaker (NepTTS-Bench pronunciation error 4.04%, FLEURS
  cloning error 5.41%); card says use it with `ENGLISH_LATIN=1`.
  GitHub README gives the actual routing rule: the cloner uses it
  **automatically for sentences with no Nepali letters** (`F5_EN_CKPT`);
  "everything with Devanagari still goes to the default model, unchanged."

Hardware — assumption confirmed:

- The only documented self-run path is a **Colab notebook on a free T4 GPU**
  (both HF card and GitHub README). The HF Space version runs on **ZeroGPU**.
- **No CPU inference path, CPU speed, or CPU RAM figure is stated in either
  primary source.** Swar must be treated as GPU-only until NepVoice benchmarks
  prove otherwise.

⚠️ **License trap in an auxiliary route:** the Swar autoclone source notes
that English-only lines *can* be routed to stock F5-TTS v1
(`ENGLISH_MODEL=1`), whose "weights are CC-BY-NC, demo use only"
(`app/pipeline/autoclone.py` in https://huggingface.co/Aarjan/swar). This is
separate from the two Swar checkpoints above. Keep that route off in any
commercial build.

Published results (source-stated, from the HF card): NepTTS-Bench (205
sentences) studio voice character error 6.19 / pronunciation error 2.92 /
UTMOS 3.82; Nepali Voice Cloning Benchmark v1.1 clean track CER 4.72%,
voice match 0.697; mixed Nepali-English (30 held-out sentences) 5.6%
character errors for the default checkpoint. UTMOS is an automatic predictor,
as the card itself notes.

---

## 5. PAWP-TTS 1.5M v3 (fixed-voice TTS)

Sources: https://huggingface.co/Firoj112/pawp-tts-1.5m and
https://arxiv.org/abs/2611.29455

| Field | Verified value |
|---|---|
| Weights license | **CC BY 4.0** — card: "Weights, ONNX graphs, and audio samples: CC BY 4.0" |
| Code license | **Apache 2.0** (card, code at https://github.com/Firojpaudel/PAWP_TTS) — a split the starting assumption did not mention |
| Revision | `dfe0fd6f3034e498025844035fe92c68dbc1efea` (HF API, last modified 2026-11-28) |
| Gated | No (`gated: false`) |
| Parameters | Card/paper: **1,490,390**. HF safetensors metadata total: **1,490,358** (see contradiction #7) |
| Size | `model.safetensors` **5,986,448 bytes** (≈5.98 MB FP32, as assumed) |
| Architecture | Non-autoregressive, no LM at inference; causal depthwise ConvNeXt1D + framewise iSTFT neural waveform decoder; deterministic rule/lexicon frontend (105,868-word Nepali lexicon, 128-token phonological inventory) |
| Input | Text: English, Nepali, and Devanagari+Latin code-mixed in one model |
| Output | **24,000 Hz PCM** end-to-end |
| ONNX | Yes — split graphs in `onnx/`: `pawp_en_encoder_dur.onnx` (1,277,724 B), `pawp_en_frame_decoder.onnx` (4,007,906 B), and the same pair for `ne`, plus progress .npz files. Note: **separate EN and NE graphs**, not one unified graph; the card states running the code-mixed path (both language residuals) costs +29% per chunk. |
| Voice | **Single target speaker identity. Voice cloning: NO** — card Limitations, verbatim: "Single target speaker identity at inference time (no zero-shot voice cloning)." Samples are explicitly labelled "Single Target Voice". Assumption confirmed. |
| Paper | arXiv:2611.29455, *PAWP-TTS: Phoneme-Aware Weight Programming for Compact Bilingual English-Nepali Speech Synthesis*, Firoj Paudel, submitted 22 Nov 2026. It exists and matches the card. |

Latency figures on the card are measured on a **4-thread x86_64 CPU**
(ONNX folded graph TTFA p50 1.11 ms per 60 ms chunk, RTF 0.0058). NepVoice's
target is **2 cores** — these numbers must be re-measured at 2 threads, not
carried over.

Card honesty notes worth keeping: training-time metrics are "partly
circular" (the recogniser also filtered training data); independent
re-scoring gives Nepali CER 19.46% (n=30) with recognisers the card itself
calls "weak on Nepali"; **no listening test (MOS) has been run yet**.
Naturalness is unproven by the source's own admission — human listening
evaluation is mandatory before adoption, as the spec already plans.

---

## 6. Datasets

### 6.1 OpenSLR SLR54 — Large Nepali ASR training data set

Source: https://www.openslr.org/54/

- License: **Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**.
- Content: transcribed Nepali audio, **~157K utterances** (the HF OpenSLR
  mirror, https://huggingface.co/datasets/openslr/openslr, counts SLR54 at
  157,905 examples); WAV files plus `utt_spk_text.tsv` (FileID, anonymized
  UserID, transcription). Copyright 2016–2018 Google.
- The OpenSLR page itself states **no total hours**. The collecting paper
  (Kjartansson et al., SLTU 2018, DOI 10.21437/SLTU.2018-11, cited on the
  OpenSLR page) tabulates Nepali at 157,905 recordings / 165 hours /
  527 speakers — cite the paper, not the download page, for hours.
- Gated: no; direct zip downloads from mirrors (16 zips of ~580 MB each).
- Implication already visible in §4: training on SLR54 is one reason Swar's
  weights are CC BY-SA. NepVoice's own release license strategy must assume
  share-alike pressure from this corpus.

### 6.2 Mozilla Common Voice — Nepali

Sources: https://mozilladatacollective.com/datasets (Mozilla Data Collective
listing) and the Common Voice dataset cards on HF
(e.g. https://huggingface.co/datasets/fsicoli/common_voice_21_0)

- Distribution has moved off HF: the current channel is **Mozilla Data
  Collective**. Its listing for **Common Voice Scripted Speech 27.0 –
  Nepali** states: **License CC0-1.0, Locale ne-NP, Task ASR, Format MP3,
  Size 40.55 MB**. (The user's supplied MDC dataset URL is consistent with
  this listing.)
- License CC0 is confirmed across all Common Voice versions (older HF cards
  state "Public Domain, CC-0").
- ⚠️ **Hours not verified for v27.** The MDC listing found gives size, not
  hours. Secondary reporting of Mozilla's Nov 2026 language statistics puts
  Nepali at ~**2.2 recorded hours / ~1.4 validated hours** (66 speakers).
  So "~2 hours" in the starting spec is the *recorded* total across the
  corpus's history, not a validated-hours figure and not a v27-specific
  number. Nepali Common Voice is a very small supplement either way.

### 6.3 google/fleurs

Source: https://huggingface.co/datasets/google/fleurs

- License: **CC BY 4.0** (HF API card data). Gated: no.
  Revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Configs include both **`ne_np`** (Nepali) and **`en_us`** (English), among
  100+ language configs — so one dataset supplies both of NepVoice's
  monolingual evaluation sets in the same format.
- Cross-check: Kriti's card uses the FLEURS Nepali test split (726 sentences)
  and Swar's card lists FLEURS as CC BY 4.0 training data — consistent.

### 6.4 saileshbro/nepali-cs-asr — Nepali-English code-switched ASR

Source: https://huggingface.co/datasets/saileshbro/nepali-cs-asr

| Field | Verified value |
|---|---|
| Current revision | `079f83b086ee77312890be553de3c88a7670044b` (HF API, last modified 2026-11-01) |
| Current license (v2) | **CC BY-NC 4.0** (card metadata and License section) |
| Previous license (v1) | **CC BY 4.0** — card, verbatim: "The previous revision (v1, speaker-overlapped by 3 videos, CC BY 4.0) remains loadable via `revision="0572d9cc7f4454984c87d6cac9685c78430c8582"`" and "v1 was CC BY 4.0; v2 tightens to non-commercial". Results on v1 are not comparable to v2. |
| Size | **58.42 hours** (card summary says "~59-hour"), **20,805 clips**, 20 YouTube channels, 161 videos |
| Audio | WAV, **16 kHz, mono, 16-bit**, loudness-normalised to −20 dBFS; source MP4 clips also included |
| Splits | v2 is **channel-disjoint**: train 16,702 clips / 15 channels, validation 2,338 / 3, test 1,765 / 2. Plus an `augmented` config (train-only offline-augmented shards). |
| Transcripts | `transcription` = mixed-script canonical label (Devanagari Nepali + Latin English — exactly NepVoice's target convention; tokens 34.0% English / 66.0% Nepali, 94.5% of clips intra-sententially code-switched). Also `transcription_devanagari` and `transcription_romanized` derived columns. |
| Gated | No (`gated: false`) |

⚠️ Label-quality flags from the card itself:

- "Most transcripts are **silver labels**: machine-generated and audited, not
  listened to." Human-verified rows as of 2026-08-03: train 586, validation
  23, test 168.
- The test split "is not fully synchronised" (319 further verified rows held
  back over a provenance-key problem).
- **`excluded_from_training.json` lists 1,615 published clips** whose labels
  carry irreparable defects (1,587 notation-paraphrase, 23 hyphen-operator,
  5 speed-artifact); trainers are told to skip them.
- Derived columns (`transcription_devanagari`, `transcription_romanized`,
  stored `cmi`/`speech_type` for thousands of rows) are stale relative to
  `transcription`. Use `transcription` only.

**Commercial conclusion (unchanged, now per-revision):** v2 (current) is
NC — excluded from commercial training, as the spec requires. The v1 revision
at SHA `0572d9cc7f4454984c87d6cac9685c78430c8582` was CC BY 4.0; whether
training on that specific older revision is acceptable is a deliberate
licensing decision to record, not an accident to stumble into — and v1 has
speaker overlap between splits, so its test numbers are not clean.

---

## 7. Pinned revisions for NepVoice (as verified 2026-12-01)

| Artifact | Revision (HF SHA) |
|---|---|
| ARTPARK-IISc/SraVaani-0.5-live | `29a15303a55673367134eee9e1d18cb1a2dcaabf` |
| Aarjan/kriti-telephony | `fb1d34a103cd6f74de2cb64cf161c810349f0de6` |
| harrrshall/kriti (currently disabled on HF) | `e8b81284af1d345a256c47f029e3630d4e3aa909` |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Aarjan/swar | `8ca6f1bbc9da567d92158822e24673c2084e7e86` |
| Firoj112/pawp-tts-1.5m | `dfe0fd6f3034e498025844035fe92c68dbc1efea` |
| google/fleurs (dataset) | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` |
| saileshbro/nepali-cs-asr (dataset, v2) | `079f83b086ee77312890be553de3c88a7670044b` |
| saileshbro/nepali-cs-asr (dataset, v1, CC BY 4.0) | `0572d9cc7f4454984c87d6cac9685c78430c8582` (SHA given in the dataset card) |

## 8. What this verification did NOT establish

- No model was downloaded or run. All speed/WER figures are the sources' own
  published numbers, on their hardware (notably Apple M5 for Kriti, 4-thread
  x86 for PAWP, unspecified CPU for SraVaani) — none is a 2-vCPU/8 GB VPS
  measurement.
- Whether SraVaani's gated fine-tuning checkpoints will be granted, and on
  what timeline, is unknown.
- Common Voice 27 Nepali hours (recorded or validated) are not published on
  the MDC listing found.
- Qwen3's actual Nepali conversational quality is claimed nowhere in primary
  sources; it remains a Phase 5 benchmark task.
