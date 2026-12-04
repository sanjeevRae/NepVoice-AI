"""ASR backend: the recipe-v4 Conformer CTC, FP32 ONNX (Phase D decision).

Phase D (2026-12-04): FP32 RTF 0.038 on 2 CPU threads, INT8 slower at equal
CER - so production loads the FP32 graph. The dynamo exporter writes weights
to a sidecar (.onnx.data) in the same directory; keep both files together.
Greedy CTC decode for now; NB13's beam + KenLM output can replace `decode`.
"""
import json
from pathlib import Path

import numpy as np

from .audio import ASR_RATE
from .features import log_mel_cmvn


class BackendUnavailable(Exception):
    pass


class OnnxASR:
    def __init__(self, onnx_path: str, vocab_path: str, threads: int = 2):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise BackendUnavailable(f'onnxruntime not installed: {e}')
        p = Path(onnx_path)
        if not p.exists():
            raise BackendUnavailable(f'ASR model not found: {onnx_path}')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(p), sess_options=opts, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.itos = json.loads(Path(vocab_path).read_text(encoding='utf-8'))['itos']

    def transcribe(self, wav: np.ndarray, rate: int = ASR_RATE) -> str:
        if rate != ASR_RATE:
            raise ValueError(f'/transcribe expects {ASR_RATE} Hz PCM, got {rate}')
        feats = log_mel_cmvn(wav)                       # (T, 80)
        x = feats[None, :, :]                           # (1, T, 80)
        logits = self.sess.run(None, {self.input_name: x})[0]   # (1, T', V)
        return self.decode(logits[0].argmax(-1).tolist())

    def decode(self, ids) -> str:
        out, prev = [], None
        for i in ids:
            if i != 0 and i != prev:
                out.append(self.itos[i])
            prev = i
        return ''.join(out).replace('<unk>', '').strip()
