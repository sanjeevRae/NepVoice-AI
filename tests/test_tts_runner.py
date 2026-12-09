"""PAWP-TTS runner mechanics: length regulation + iSTFT (pure NumPy parts),
plus a smoke test of the full neural path when the model assets are present
(assets/pawp, HF Firoj112/pawp-tts-1.5m @ dfe0fd6f). Synthetic phoneme ids
produce gibberish audio - these tests check the plumbing, not pronunciation.
"""
import unittest
from pathlib import Path

import numpy as np

from src.service.tts import HOP, N_FFT, PawpTTS, _expand_frames, _istft

ASSETS = Path(__file__).resolve().parent.parent / 'assets' / 'pawp'


class ExpandFramesTests(unittest.TestCase):
    def test_repeat_and_progress(self):
        enc_h = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)  # (1, 2, 2)
        durations = np.array([[2.0, 3.0]], dtype=np.float32)
        prog_w = np.eye(2, dtype=np.float32)
        prog_b = np.zeros(2, dtype=np.float32)
        out = _expand_frames(enc_h, durations, prog_w, prog_b)
        self.assertEqual(out.shape, (1, 5, 2))
        # token 0 (d=2): progress [0, 1/2] then [1/2, 0]
        np.testing.assert_allclose(out[0, 0], [1.0, 0.5], atol=1e-6)
        np.testing.assert_allclose(out[0, 1], [1.5, 0.0], atol=1e-6)
        # token 1 (d=3) occupies frames 2-4: progress [0, 2/3] ... [2/3, 0]
        np.testing.assert_allclose(out[0, 2], [0.0, 1 + 2 / 3], atol=1e-6)
        np.testing.assert_allclose(out[0, 4], [2 / 3, 1.0], atol=1e-6)

    def test_min_duration_one(self):
        enc_h = np.ones((1, 1, 2), dtype=np.float32)
        out = _expand_frames(enc_h, np.array([[0.2]]), np.eye(2, dtype=np.float32),
                             np.zeros(2, dtype=np.float32))
        self.assertEqual(out.shape, (1, 1, 2))


class IstftTests(unittest.TestCase):
    def test_roundtrip_sine(self):
        rate = 24000
        t = np.arange(rate) / rate
        wav = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        padded = np.pad(wav, N_FFT // 2, mode='reflect')
        frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
        spec = np.fft.rfft(frames * window, axis=1).T  # (bins, T)
        back = _istft(spec.real, spec.imag, window)
        self.assertEqual(len(back), len(wav))
        mid = slice(2000, -2000)
        err = float(np.abs(back[mid] - wav[mid]).max())
        self.assertLess(err, 0.02)


@unittest.skipUnless((ASSETS / 'onnx').exists(), 'PAWP assets not downloaded')
class PawpNeuralPathTests(unittest.TestCase):
    def test_both_languages_produce_audio(self):
        tts = PawpTTS(str(ASSETS), threads=2)
        rng = np.random.RandomState(0)
        n = 24
        phon = rng.randint(5, 60, size=n)
        stress = np.zeros(n, dtype=np.int64)
        flags = np.zeros((n, 4), dtype=np.float32)
        flags[0, 0] = 1.0
        flags[-1, 1] = 1.0
        for lang, lid in (('ne', 2), ('en', 1)):
            with self.subTest(lang=lang):
                wav = tts.synthesize_tokens(
                    phon, np.full(n, lid), stress, flags, lang=lang)
                self.assertTrue(np.isfinite(wav).all())
                self.assertGreater(len(wav), 24000)  # > 1 s for 24 tokens
                self.assertGreater(float(np.sqrt((wav ** 2).mean())), 0.01)


if __name__ == '__main__':
    unittest.main()
