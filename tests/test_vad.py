"""Non-speech gate tests: replicas of the NB21 probe set (same generator
parameters) must be rejected; synthetic speech-like signals must pass.
Real-call validation is still owed at deploy time.
"""
import unittest

import numpy as np

from src.service.audio import has_speech

RATE = 16000


def nb21_probes():
    rng = np.random.RandomState(7)
    return {
        'silence_2s': np.zeros(2 * RATE, dtype=np.float32),
        'silence_5s': np.zeros(5 * RATE, dtype=np.float32),
        'white_noise_3s': (rng.randn(3 * RATE) * 0.05).astype(np.float32),
        'sine_440_3s': (np.sin(2 * np.pi * 440 * np.arange(3 * RATE) / RATE) * 0.1).astype(np.float32),
        'noise_bursts_4s': (rng.randn(4 * RATE) * 0.02 * (np.arange(4 * RATE) % 8000 < 2000)).astype(np.float32),
    }


def speech_like(seconds=2.0, amp=0.3, seed=3):
    """Harmonic stack (f0 120 Hz) under a syllabic on/off envelope."""
    rng = np.random.RandomState(seed)
    t = np.arange(int(RATE * seconds)) / RATE
    sig = sum((1.0 / k) * np.sin(2 * np.pi * 120 * k * t + rng.uniform(0, 6.28))
              for k in range(1, 13))
    env = (np.sin(2 * np.pi * 3.2 * t) > -0.2).astype(np.float32)
    env = np.convolve(env, np.ones(400) / 400, mode='same')
    sig = sig * env
    return (sig / np.max(np.abs(sig)) * amp).astype(np.float32)


class VadGateTests(unittest.TestCase):
    def test_nb21_probes_rejected(self):
        for name, wav in nb21_probes().items():
            with self.subTest(probe=name):
                self.assertFalse(has_speech(wav, RATE))

    def test_speech_like_passes(self):
        self.assertTrue(has_speech(speech_like(amp=0.3), RATE))

    def test_quiet_speech_like_passes(self):
        self.assertTrue(has_speech(speech_like(amp=0.08), RATE))

    def test_too_short_rejected(self):
        self.assertFalse(has_speech(speech_like(seconds=0.1), RATE))


if __name__ == '__main__':
    unittest.main()
