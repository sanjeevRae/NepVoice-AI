"""PAWP frontend bridge tests (author's package, vendored @ 4c61307e).

Acceptance = the author's own GOLD_300 frontend cases, run through the
bridge subprocess, plus the sibilant invariant from the author's CLI
validation. Skipped when the vendored package has not been fetched.
End-to-end synthesize() smoke runs when the model assets are present too.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
VENDOR_SRC = REPO / 'vendor' / 'pawp' / 'src'
ASSETS = REPO / 'assets' / 'pawp'


@unittest.skipUnless(VENDOR_SRC.exists(), 'vendored PAWP frontend not fetched')
class FrontendBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(VENDOR_SRC))
        from src.service.tts import PawpFrontend
        cls.fe = PawpFrontend(str(VENDOR_SRC))

    def test_gold_subset_exact(self):
        from pawp_tts.domain.evaluation.frontend_validation import GOLD_300_CASES
        for case in GOLD_300_CASES[:25]:
            with self.subTest(word=case.word):
                out = self.fe.phonemize(case.word)
                got = tuple(s for s in out['symbols'] if not s.startswith('<'))
                self.assertEqual(got, tuple(case.expected_ipa))

    def test_sibilant_invariant(self):
        out = self.fe.phonemize('शहर सस्तो षड्यन्त्र')
        self.assertNotIn('ʃ', out['symbols'])

    def test_routes(self):
        self.assertEqual(self.fe.phonemize('नमस्ते, तपाईंलाई कस्तो छ?')['route'], 'ne')
        out = self.fe.phonemize('आज मेरो officeमा meeting छ।')
        self.assertEqual(out['route'], 'ne')  # NE majority, EN words embedded


@unittest.skipUnless(VENDOR_SRC.exists() and (ASSETS / 'onnx').exists(),
                     'PAWP frontend or assets missing')
class SynthesizeEndToEndTests(unittest.TestCase):
    def test_nepali_sentence_audio(self):
        from src.service.tts import PawpTTS
        tts = PawpTTS(str(ASSETS), threads=2, pawp_src=str(VENDOR_SRC))
        wav = tts.synthesize('नमस्ते, तपाईंलाई कस्तो छ?')
        self.assertTrue(np.isfinite(wav).all())
        self.assertGreater(len(wav), 24000)
        self.assertGreater(float(np.sqrt((wav ** 2).mean())), 0.01)


if __name__ == '__main__':
    unittest.main()
