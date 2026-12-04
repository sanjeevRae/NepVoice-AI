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
