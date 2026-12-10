"""Service configuration from the environment (deploy-time values only)."""
import os
from dataclasses import dataclass
from pathlib import Path


def _default_pawp_src() -> str:
    """The vendored frontend next to the repo, when it has been fetched."""
    cand = Path(__file__).resolve().parents[2] / 'vendor' / 'pawp' / 'src'
    return str(cand) if cand.is_dir() else ''


@dataclass
class Config:
    host: str = '127.0.0.1'
    port: int = 8765
    asr_onnx: str = ''          # NEPVOICE_ASR_ONNX: path to asr_fp32.onnx (sidecar alongside)
    vocab: str = ''             # NEPVOICE_VOCAB: path to vocab.json from the training run
    lm_arpa: str = ''           # NEPVOICE_LM_ARPA: path to lm.arpa (NB17 output); empty = greedy decode
    asr_alpha: float = 0.6      # NEPVOICE_ASR_ALPHA: shipped beam LM weight (NB17)
    asr_beta: float = 1.5       # NEPVOICE_ASR_BETA: shipped beam word bonus (NB17)
    tts_dir: str = ''           # NEPVOICE_TTS_DIR: directory holding the pawp onnx/ graphs
    pawp_src: str = ''          # NEPVOICE_PAWP_SRC: vendored PAWP frontend src/ (bridge target)
    llama_url: str = ''         # LLAMA_SERVER_URL: e.g. http://127.0.0.1:8080 (llama.cpp server)
    asr_threads: int = 2        # the production box has 2 vCPU

    @classmethod
    def from_env(cls) -> 'Config':
        return cls(
            host=os.environ.get('NEPVOICE_HOST', '127.0.0.1'),
            port=int(os.environ.get('NEPVOICE_PORT', '8765')),
            asr_onnx=os.environ.get('NEPVOICE_ASR_ONNX', ''),
            vocab=os.environ.get('NEPVOICE_VOCAB', ''),
            lm_arpa=os.environ.get('NEPVOICE_LM_ARPA', ''),
            asr_alpha=float(os.environ.get('NEPVOICE_ASR_ALPHA', '0.6')),
            asr_beta=float(os.environ.get('NEPVOICE_ASR_BETA', '1.5')),
            tts_dir=os.environ.get('NEPVOICE_TTS_DIR', ''),
            pawp_src=os.environ.get('NEPVOICE_PAWP_SRC', '') or _default_pawp_src(),
            llama_url=os.environ.get('LLAMA_SERVER_URL', ''),
            asr_threads=int(os.environ.get('NEPVOICE_ASR_THREADS', '2')),
        )
