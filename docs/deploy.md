# NepVoice deploy runbook (VPS, Ubuntu, 2 vCPU / 8 GB, no GPU)

Target: one simultaneous phone call. All inference is local; no external APIs.
Service contract (Open-Call): GET /health, POST /transcribe (16 kHz PCM in,
text out), POST /respond (kbContext-only), POST /synthesize (text in,
24 kHz PCM out). See docs/open-call-integration.md.

## 1. Host packages

    apt-get update && apt-get install -y \
        python3 python3-pip espeak-ng cmake build-essential git curl

- espeak-ng provides libespeak-ng + the CLI: REQUIRED by the PAWP English
  frontend for out-of-lexicon English words (Nepali and lexicon English
  work without it, but install it - real callers say brand names).
- Python packages (versions verified on the build VM 2026-12-10):

    pip3 install --break-system-packages onnxruntime numpy soundfile pytest

  (soundfile/pytest only needed for tests and sample generation.)

## 2. Code + vendored frontend

    git clone git@github.com:sanjeevRae/NepVoice-AI.git /opt/nepvoice
    cd /opt/nepvoice
    # PAWP frontend, pinned (Apache 2.0; approved by Meena 2026-12-10):
    curl -sL https://codeload.github.com/Firojpaudel/PAWP_TTS/tar.gz/4c61307ecefeb1ea42452f2575fc3f80514c5742 \
      | tar -xz -C vendor && mv vendor/PAWP_TTS-4c61307e* vendor/pawp

## 3. Model artifacts -> /opt/nepvoice/assets/

| File(s) | Source | Destination |
|---|---|---|
| asr_fp32.onnx + asr_fp32.onnx.data | Kaggle sanjeeeeprai/main75v15br225-onnx-export V2 (Sunna V1 main export, see release/sunna-v1-manifest.json) | assets/asr/ |
| vocab.json | Kaggle sanjeeeeprai/71-weighted-average-main-v15br2 output (127 tokens) | assets/asr/ |
| lm.arpa (old LM) | Kaggle NB35 output sanjeebrae/notebookc7fa75ee9e | assets/asr/ |
| lm_v3.arpa | Kaggle NB48 output sanjeebrae/notebook724be40b2c (formal/mixed routing, wired in service) | assets/asr/ |
| pawp onnx/ pairs + progress npz, config.yaml | HF Firoj112/pawp-tts-1.5m @ dfe0fd6f | assets/pawp/ (onnx/ inside) |
| Qwen3-0.6B-Q8_0.gguf (~0.64 GB) | HF Qwen/Qwen3-0.6B-GGUF (official repo ships Q8_0 only) | assets/brain/ |

Pull the four Kaggle outputs with the pinned script (needs the kaggle
CLI plus Meena's Kaggle credentials on the box; the script only checks
credentials exist, never reads/prints values, copies only the five
wanted files, refuses to overwrite a differing asset without --force,
and runs the verifier itself):

    pip3 install --break-system-packages kaggle   # if CLI missing
    python3 scripts/pull_sunna_assets.py --dry-run   # plan first
    python3 scripts/pull_sunna_assets.py             # pull + verify

Verify against release/sunna-v1-manifest.json before starting (`python3 scripts/verify_sunna_assets.py --assets-dir /opt/nepvoice/assets/asr` must PASS):
checkpoint sha256_16 ef3c9f7004a651aa, ONNX export output total 230.02 MB,
FP32 RTF 0.039 / bench CER 0.0566 (n=200).

## 4. Brain (llama.cpp)

    git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp
    cd /opt/llama.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      && cmake --build build -j 2 --target llama-server
    ./build/bin/llama-server -m /opt/nepvoice/assets/brain/Qwen3-0.6B-Q8_0.gguf \
      --host 127.0.0.1 --port 8090 -t 2 -c 4096 --reasoning-budget 0

--reasoning-budget 0 keeps Qwen3 from emitting think blocks (the /respond
contract needs a direct 1-2 sentence answer). The service brain client
posts to /v1/chat/completions with a 20 s timeout and falls back to the
extractive responder if the server is down.

## 5. Service env + run

    export NEPVOICE_HOST=127.0.0.1
    export NEPVOICE_PORT=8080
    export NEPVOICE_ASR_ONNX=/opt/nepvoice/assets/asr/asr_fp32.onnx
    export NEPVOICE_VOCAB=/opt/nepvoice/assets/asr/vocab.json
    export NEPVOICE_LM_ARPA=/opt/nepvoice/assets/asr/lm.arpa
    export NEPVOICE_LM_V3_ARPA=/opt/nepvoice/assets/asr/lm_v3.arpa
    export NEPVOICE_ASR_MODE=normal
    export NEPVOICE_TTS_DIR=/opt/nepvoice/assets/pawp
    export NEPVOICE_PAWP_SRC=/opt/nepvoice/vendor/pawp/src
    export LLAMA_SERVER_URL=http://127.0.0.1:8090
    export NEPVOICE_ASR_THREADS=2
    cd /opt/nepvoice && python3 -m src.service.app

Run both processes under systemd units (llama-server + nepvoice), restart
on failure, start llama-server first. Bind stays 127.0.0.1; Open-Call
reaches the service on the same box/VPN.

## 6. Verify (in order)

1. `python3 -m pytest tests/ -q` in /opt/nepvoice - all green.
2. `curl localhost:8080/health` - backends report ready.
3. /synthesize a Nepali sentence and an English sentence with an uncommon
   word (proves espeak path) - listen to both.
4. /transcribe a recorded 16 kHz call clip - check text sanity. Mode is
   caller-picked (no auto language ID yet): POST /transcribe?mode=normal
   (default), formal, mixed, or english; /health lists asr_modes that have
   their exact LM loaded. Both LM files must be set for all four modes.
5. /respond with a sample kbContext - answer must use ONLY the context.
6. Real-call audio: re-check the non-speech gate (src/service/audio.py
   thresholds were tuned on synthetic probes) - adjust only on measurement.
7. Full Open-Call loop test call.

## Notes

- FP32 ASR ONNX ships (V1 main RTF 0.039 measured, NB08 export); INT8 is slower on CPU here (RTF 0.096).
- PAWP route for a mixed sentence picks the majority language's graph pair;
  code-mix quality is judged by the listening test, not assumed.
- The PAWP voice is a fixed single speaker (no cloning on CPU). Sarita
  cloning stays on the GPU worker (Swar), off the VPS path.
