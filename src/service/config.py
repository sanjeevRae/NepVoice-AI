"""Service configuration from the environment (deploy-time values only)."""
import os
from dataclasses import dataclass
from pathlib import Path


# Adopted 2026-12-28 (NB73 grid on the weighted-average main, see
# release/sunna-v1-manifest.json): per-language LM routing.
# mode -> (lm key, alpha, beta). 'old' = NB35 lm.arpa, 'lm_v3' = NB48 lm_v3.arpa.
LM_ROUTING = {
    'normal': ('old', 0.9, 0.5),    # normal Nepali WER 0.1419
    'formal': ('lm_v3', 0.6, 0.5),   # formal Nepali (FLEURS) WER 0.3020
    'mixed': ('lm_v3', 0.6, 0.5),    # code-switch WER 0.4075
    'english': ('old', 0.75, 0.5),   # English WER 0.2060
}
DEFAULT_MODE = 'normal'


def resolve_route(mode: str, available_lms, legacy_alpha: float = 0.6,
                  legacy_beta: float = 1.5):
    """Pick (lm_key, alpha, beta) for a mode, or None for greedy decode.

    Exact routed settings only when that mode's LM is loaded. If only one
    other LM is loaded, fall back to the legacy single-LM settings rather
    than pairing a routed alpha/beta with the wrong LM (unmeasured combo).
    """
    if mode not in LM_ROUTING:
        raise ValueError(f'unknown ASR mode {mode!r}; expected one of {sorted(LM_ROUTING)}')
    available = set(available_lms)
    if not available:
        return None
    lm_key, alpha, beta = LM_ROUTING[mode]
    if lm_key in available:
        return lm_key, alpha, beta
    return sorted(available)[0], legacy_alpha, legacy_beta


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
    lm_arpa: str = ''           # NEPVOICE_LM_ARPA: old LM lm.arpa (NB35); both LMs empty = greedy
    lm_v3_arpa: str = ''        # NEPVOICE_LM_V3_ARPA: lm_v3.arpa (NB48) for formal/mixed modes
    asr_mode: str = DEFAULT_MODE  # NEPVOICE_ASR_MODE: default mode when /transcribe gives none
    asr_alpha: float = 0.6      # NEPVOICE_ASR_ALPHA: legacy single-LM fallback weight only
    asr_beta: float = 1.5       # NEPVOICE_ASR_BETA: legacy single-LM fallback bonus only
    tts_dir: str = ''           # NEPVOICE_TTS_DIR: directory holding the pawp onnx/ graphs
    pawp_src: str = ''          # NEPVOICE_PAWP_SRC: vendored PAWP frontend src/ (bridge target)
    llama_url: str = ''         # LLAMA_SERVER_URL: e.g. http://127.0.0.1:8080 (llama.cpp server)
    asr_threads: int = 2        # the production box has 2 vCPU

    @classmethod
    def from_env(cls) -> 'Config':
        mode = os.environ.get('NEPVOICE_ASR_MODE', DEFAULT_MODE)
        if mode not in LM_ROUTING:
            raise ValueError(f'NEPVOICE_ASR_MODE={mode!r}; expected one of {sorted(LM_ROUTING)}')
        return cls(
            host=os.environ.get('NEPVOICE_HOST', '127.0.0.1'),
            port=int(os.environ.get('NEPVOICE_PORT', '8765')),
            asr_onnx=os.environ.get('NEPVOICE_ASR_ONNX', ''),
            vocab=os.environ.get('NEPVOICE_VOCAB', ''),
            lm_arpa=os.environ.get('NEPVOICE_LM_ARPA', ''),
            lm_v3_arpa=os.environ.get('NEPVOICE_LM_V3_ARPA', ''),
            asr_mode=mode,
            asr_alpha=float(os.environ.get('NEPVOICE_ASR_ALPHA', '0.6')),
            asr_beta=float(os.environ.get('NEPVOICE_ASR_BETA', '1.5')),
            tts_dir=os.environ.get('NEPVOICE_TTS_DIR', ''),
            pawp_src=os.environ.get('NEPVOICE_PAWP_SRC', '') or _default_pawp_src(),
            llama_url=os.environ.get('LLAMA_SERVER_URL', ''),
            asr_threads=int(os.environ.get('NEPVOICE_ASR_THREADS', '2')),
        )
