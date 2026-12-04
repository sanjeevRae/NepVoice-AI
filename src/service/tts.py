"""TTS backend: PAWP-TTS (1.5M params, ONNX, natively 24 kHz, CC BY 4.0).

The model files are wired at deploy time via NEPVOICE_TTS_DIR. Until they are
present the backend reports unavailable on /health and /synthesize returns a
clear 503 - the rest of the service (transcribe/respond) still runs.
"""
from pathlib import Path

import numpy as np

from .asr import BackendUnavailable
from .audio import TTS_RATE, resample_linear


class PawpTTS:
    native_rate = TTS_RATE  # PAWP-TTS synthesises at 24 kHz

    def __init__(self, model_dir: str):
        d = Path(model_dir or '')
        self.model_path = d / 'pawp.onnx'
        if not self.model_path.exists():
            raise BackendUnavailable(f'PAWP-TTS model not found in {model_dir!r}')
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise BackendUnavailable(f'onnxruntime not installed: {e}')
        self.sess = ort.InferenceSession(str(self.model_path), providers=['CPUExecutionProvider'])

    def synthesize(self, text: str) -> np.ndarray:
        # The exact PAWP input encoding is set when the model files land;
        # see docs/SPEC.md (Mouth). Kept behind this method on purpose.
        raise BackendUnavailable('PAWP-TTS input wiring pending model files')
