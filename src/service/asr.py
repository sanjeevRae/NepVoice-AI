"""ASR backend: the recipe-v4 Conformer CTC, FP32 ONNX (Phase D decision).

Phase D (2026-12-04): FP32 RTF 0.038 on 2 CPU threads, INT8 slower at equal
CER - so production loads the FP32 graph. The dynamo exporter writes weights
to a sidecar (.onnx.data) in the same directory; keep both files together.
Final export (NB08 on the epoch-18 best checkpoint, 2026-12-09): FP32 RTF
0.027, INT8 again slower - FP32 confirmed.

Decoder: beam search + char LM when lm.arpa is configured (NB17 verdict on
the final checkpoint: shipped alpha=0.6 / beta=1.5 HOLDS on held-out
code-mixed eval and improves NE/EN - val NE CER 0.0557 vs 0.0673 greedy);
greedy CTC decode otherwise. Non-speech audio returns '' via the energy +
spectral gate in audio.py (NB21: the model hallucinates a stray letter on
silence / noise / tones).
"""
import json
from pathlib import Path

import numpy as np

from .audio import ASR_RATE, has_speech
from .features import log_mel_cmvn


class BackendUnavailable(Exception):
    pass


class OnnxASR:
    def __init__(self, onnx_path: str, vocab_path: str, threads: int = 2,
                 lm_path: str = '', alpha: float = 0.6, beta: float = 1.5):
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
        self.lm = None
        self.alpha, self.beta = alpha, beta
        if lm_path:
            if not Path(lm_path).exists():
                raise BackendUnavailable(f'ASR LM not found: {lm_path}')
            from .beam import ArpaLM
            self.lm = ArpaLM(lm_path)

    def transcribe(self, wav: np.ndarray, rate: int = ASR_RATE) -> str:
        if rate != ASR_RATE:
            raise ValueError(f'/transcribe expects {ASR_RATE} Hz PCM, got {rate}')
        if not has_speech(wav, rate):
            return ''
        feats = log_mel_cmvn(wav)                       # (T, 80)
        x = feats[None, :, :]                           # (1, T, 80)
        logits = self.sess.run(None, {self.input_name: x})[0]   # (1, T', V)
        if self.lm is not None:
            from .beam import beam_decode
            lp = _log_softmax(np.asarray(logits[0], dtype=np.float64))
            return beam_decode(lp, self.itos, self.lm, self.alpha, self.beta) \
                .replace('<unk>', '').strip()
        return self.decode(logits[0].argmax(-1).tolist())

    def decode(self, ids) -> str:
        out, prev = [], None
        for i in ids:
            if i != 0 and i != prev:
                out.append(self.itos[i])
            prev = i
        return ''.join(out).replace('<unk>', '').strip()


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
