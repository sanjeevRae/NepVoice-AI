"""TTS backend: PAWP-TTS 1.5M v3 (fixed voice, ONNX, natively 24 kHz).

Weights CC BY 4.0, code Apache 2.0 - Firoj112/pawp-tts-1.5m on Hugging Face,
pinned revision dfe0fd6f3034e498025844035fe92c68dbc1efea. The HF layout is
split FOLDED MONOLINGUAL graphs, not one file:

    <dir>/onnx/pawp_{en,ne}_encoder_dur.onnx    tokens -> enc_h, durations
    <dir>/onnx/pawp_{en,ne}_frame_decoder.onnx  frame_h -> mel, real, imag spec
    <dir>/onnx/pawp_{en,ne}_progress.npz        length-regulator progress proj

The runner below (encoder -> duration expansion with the progress feature ->
frame decoder -> overlap-add iSTFT) is this project's own NumPy
implementation of that published inference contract (hop 240, n_fft 1024,
periodic Hann, pacing 1.04 = the author's calibrated value).

Text -> tokens is the upstream phoneme frontend (128-token inventory,
per-token language / stress / boundary flags). That port is a separate step:
until it lands, synthesize(text) reports unavailable while
synthesize_tokens() runs the full neural path.
"""
from pathlib import Path

import numpy as np

from .asr import BackendUnavailable
from .audio import TTS_RATE

HOP = 240
N_FFT = 1024
PACING = 1.04          # author's calibrated pacing factor
COMFORT_PAD_S = 0.08   # silence padding at both ends (author's deploy value)


class PawpTTS:
    native_rate = TTS_RATE  # PAWP-TTS synthesises at 24 kHz

    def __init__(self, model_dir: str, threads: int = 2):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise BackendUnavailable(f'onnxruntime not installed: {e}')
        d = Path(model_dir or '') / 'onnx'
        self.graphs = {}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        for lang in ('en', 'ne'):
            enc = d / f'pawp_{lang}_encoder_dur.onnx'
            dec = d / f'pawp_{lang}_frame_decoder.onnx'
            prog = d / f'pawp_{lang}_progress.npz'
            if not (enc.exists() and dec.exists() and prog.exists()):
                raise BackendUnavailable(f'PAWP-TTS {lang} graphs not found in {d}')
            z = np.load(prog)
            self.graphs[lang] = (
                ort.InferenceSession(str(enc), sess_options=opts, providers=['CPUExecutionProvider']),
                ort.InferenceSession(str(dec), sess_options=opts, providers=['CPUExecutionProvider']),
                z['weight'].astype(np.float32), z['bias'].astype(np.float32),
            )
        self._hann = np.hanning(N_FFT + 1)[:-1].astype(np.float32)  # periodic Hann

    # -- neural path --------------------------------------------------------
    def synthesize_tokens(self, phoneme_ids, lang_ids, stress_ids,
                          boundary_flags, lang: str = 'ne',
                          pacing: float = PACING) -> np.ndarray:
        """Token arrays (the frontend's output) -> 24 kHz float32 waveform."""
        enc_sess, dec_sess, prog_w, prog_b = self.graphs[lang]
        enc_h, durations = enc_sess.run(None, {
            'phoneme_ids': np.asarray(phoneme_ids, dtype=np.int64)[None, :],
            'lang_ids': np.asarray(lang_ids, dtype=np.int64)[None, :],
            'stress_ids': np.asarray(stress_ids, dtype=np.int64)[None, :],
            'boundary_flags': np.asarray(boundary_flags, dtype=np.float32)[None, :, :],
        })
        frame_h = _expand_frames(enc_h, durations * float(pacing), prog_w, prog_b)
        _, real_spec, imag_spec = dec_sess.run(
            None, {'frame_h': frame_h.astype(np.float32)})
        wav = _istft(real_spec[0], imag_spec[0], self._hann)
        pad = np.zeros(int(TTS_RATE * COMFORT_PAD_S), dtype=np.float32)
        return np.concatenate([pad, wav, pad])

    # -- text path (frontend port pending) ----------------------------------
    def synthesize(self, text: str) -> np.ndarray:
        raise BackendUnavailable(
            'PAWP-TTS text frontend (phonemizer) not wired yet; '
            'the neural path is ready via synthesize_tokens')


def _expand_frames(enc_h: np.ndarray, durations: np.ndarray,
                   prog_w: np.ndarray, prog_b: np.ndarray) -> np.ndarray:
    """Length regulation: repeat each token's encoding for its duration in
    frames, adding the progress feature [t/d, (d-1-t)/d] projected by the
    exported progress weights."""
    int_durs = np.maximum(np.round(durations[0]).astype(np.int64), 1)
    expanded = np.repeat(enc_h[0], int_durs, axis=0)
    chunks = []
    for d in int_durs:
        steps = np.arange(d, dtype=np.float32)
        denom = float(max(d, 1))
        chunks.append(np.stack([steps / denom, (d - 1 - steps) / denom], axis=-1))
    prog = np.concatenate(chunks, axis=0)
    return (expanded + (prog @ prog_w.T + prog_b))[None, :, :]


def _istft(real_spec: np.ndarray, imag_spec: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Overlap-add iSTFT matching torch.istft(center=True): spec is
    (n_bins, T_frames); returns the centre-trimmed waveform."""
    n_frames = real_spec.shape[1]
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    spec = real_spec.astype(np.float32) + 1j * imag_spec.astype(np.float32)
    frames = np.fft.irfft(spec, n=N_FFT, axis=0).astype(np.float32)
    frames *= window[:, None]
    raw_len = (n_frames - 1) * HOP + N_FFT
    audio = np.zeros(raw_len, dtype=np.float32)
    env = np.zeros(raw_len, dtype=np.float32)
    win_sq = window * window
    for t in range(n_frames):
        off = t * HOP
        audio[off:off + N_FFT] += frames[:, t]
        env[off:off + N_FFT] += win_sq
    nz = env > 1e-8
    audio[nz] /= env[nz]
    pad = N_FFT // 2
    if raw_len <= 2 * pad:
        return np.zeros(0, dtype=np.float32)
    return audio[pad:raw_len - pad].astype(np.float32)
