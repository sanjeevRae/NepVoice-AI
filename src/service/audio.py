"""PCM helpers: the wire formats are fixed by the Open-Call contract."""
import numpy as np

ASR_RATE = 16000   # /transcribe input
TTS_RATE = 24000   # /synthesize output


def pcm16_to_float(raw: bytes) -> np.ndarray:
    """s16le bytes -> float32 in [-1, 1]."""
    if len(raw) % 2:
        raw = raw[:-1]
    return np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0


def float_to_pcm16(wav: np.ndarray) -> bytes:
    """float [-1, 1] -> s16le bytes, clipped."""
    w = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    return (w * 32767.0).astype('<i2').tobytes()


def resample_linear(wav: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Last-resort resampler (used only if a TTS backend's native rate differs)."""
    if src_rate == dst_rate or len(wav) == 0:
        return wav
    n_out = int(round(len(wav) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


# --- Non-speech gate -------------------------------------------------------
# NB21 (final eval suite, epoch-18 checkpoint): the ASR model writes a stray
# letter on 3/5 non-speech probes (digital silence, white noise at RMS 0.05,
# a 440 Hz sine at amplitude 0.1). The gate below rejects those three classes
# before the model runs: too-quiet audio (energy), noise-like audio (spectral
# flatness) and tone-like audio (power concentrated in a few FFT bins).
# Thresholds are tuned on replicas of the NB21 probe set plus synthetic
# speech-like signals (tests/test_vad.py); re-check on real call audio at
# deploy time (Open-Call Phase 0).

_GATE_FRAME = 400        # 25 ms at 16 kHz
_GATE_VOICED_RMS = 0.025
_GATE_MIN_VOICED = 0.08  # share of frames that must be voiced
_GATE_MIN_SECONDS = 0.25
_GATE_FLATNESS_MAX = 0.6
_GATE_TONE_BINS_90 = 6   # reject if <= this many bins hold 90% of the power


def has_speech(wav: np.ndarray, rate: int = ASR_RATE) -> bool:
    """Cheap energy + spectral gate: True only for plausibly-speech audio."""
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) < int(rate * _GATE_MIN_SECONDS):
        return False
    n_frames = len(wav) // _GATE_FRAME
    frames = wav[:n_frames * _GATE_FRAME].reshape(n_frames, _GATE_FRAME)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    voiced = frames[rms >= _GATE_VOICED_RMS]
    if len(voiced) < max(2, int(_GATE_MIN_VOICED * n_frames)):
        return False
    window = np.hanning(_GATE_FRAME).astype(np.float32)
    power = np.mean(np.abs(np.fft.rfft(voiced * window, axis=1)) ** 2, axis=0) + 1e-12
    flatness = float(np.exp(np.mean(np.log(power))) / np.mean(power))
    if flatness > _GATE_FLATNESS_MAX:
        return False  # white-noise-like
    share = np.sort(power)[::-1] / power.sum()
    bins_90 = int(np.searchsorted(np.cumsum(share), 0.9)) + 1
    if bins_90 <= _GATE_TONE_BINS_90:
        return False  # pure-tone-like
    return True
