"""Service configuration from the environment (deploy-time values only)."""
import os
from dataclasses import dataclass


@dataclass
class Config:
    host: str = '127.0.0.1'
    port: int = 8765
    asr_onnx: str = ''          # NEPVOICE_ASR_ONNX: path to asr_fp32.onnx (sidecar alongside)
    vocab: str = ''             # NEPVOICE_VOCAB: path to vocab.json from the training run
    tts_dir: str = ''           # NEPVOICE_TTS_DIR: directory holding pawp.onnx
    llama_url: str = ''         # LLAMA_SERVER_URL: e.g. http://127.0.0.1:8080 (llama.cpp server)
    asr_threads: int = 2        # the production box has 2 vCPU

    @classmethod
    def from_env(cls) -> 'Config':
        return cls(
            host=os.environ.get('NEPVOICE_HOST', '127.0.0.1'),
            port=int(os.environ.get('NEPVOICE_PORT', '8765')),
            asr_onnx=os.environ.get('NEPVOICE_ASR_ONNX', ''),
            vocab=os.environ.get('NEPVOICE_VOCAB', ''),
            tts_dir=os.environ.get('NEPVOICE_TTS_DIR', ''),
            llama_url=os.environ.get('LLAMA_SERVER_URL', ''),
            asr_threads=int(os.environ.get('NEPVOICE_ASR_THREADS', '2')),
        )
