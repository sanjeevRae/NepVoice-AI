"""Log-mel features for the ASR ONNX model.

Must match training (NB11): torchaudio MelSpectrogram(sample_rate=16000,
n_fft=400, hop_length=160, n_mels=80), natural log (+1e-6), then per-utterance
CMVN over time. torchaudio's default mel scale is HTK and its default norm is
None; the filterbank below follows that. Two details that must not drift:
the STFT window is a PERIODIC Hann (torch.hann_window default; np.hanning is
symmetric and is NOT the same), and torch's std is unbiased (ddof=1) where
numpy's defaults to ddof=0. Verified against torchaudio by the NB23 golden
notebook - a mel mismatch silently costs CER.
"""
import numpy as np

N_FFT = 400
HOP = 160
N_MELS = 80
RATE = 16000


def _hz_to_mel_htk(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz_htk(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """(N_MELS, N_FFT//2+1) triangular filters, HTK mel, no norm (torchaudio default)."""
    lo, hi = _hz_to_mel_htk(0.0), _hz_to_mel_htk(RATE / 2.0)
    pts = _mel_to_hz_htk(np.linspace(lo, hi, N_MELS + 2))
    freqs = np.linspace(0.0, RATE / 2.0, N_FFT // 2 + 1)
    fb = np.zeros((N_MELS, len(freqs)), dtype=np.float32)
    for i in range(N_MELS):
        left, centre, right = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - left) / max(centre - left, 1e-9)
        down = (right - freqs) / max(right - centre, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0.0, None)
    return fb


_FB = None


def log_mel_cmvn(wav: np.ndarray) -> np.ndarray:
    """float32 mono 16 kHz -> (T, 80) log-mel with per-utterance CMVN."""
    global _FB
    if _FB is None:
        _FB = mel_filterbank()
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) < N_FFT:
        wav = np.pad(wav, (0, N_FFT - len(wav)))
    # Reflect padding matches torchaudio's default center=True framing.
    padded = np.pad(wav, N_FFT // 2, mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    # Periodic Hann, matching torch.hann_window (torchaudio's STFT window).
    n = np.arange(N_FFT, dtype=np.float32)
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)).astype(np.float32)
    spec = np.fft.rfft(frames * window, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ _FB.T
    feats = np.log(mel + 1e-6)
    # torch .std defaults to unbiased (ddof=1); match it.
    feats = (feats - feats.mean(0, keepdims=True)) / (feats.std(0, keepdims=True, ddof=1) + 1e-5)
    return feats.astype(np.float32)
