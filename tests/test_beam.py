"""Beam decoder tests: the LM must be able to override greedy acoustics.

Scenario: acoustics slightly prefer 'b' over ' ' after 'a', but the LM
strongly prefers the word boundary ('a b' over 'ab'). Greedy collapses to
'ab'; beam + LM (alpha=1.0 to make the LM decisive) must return 'a b'.
The ARPA fixture mirrors the NB17 parser format (tab-separated, space shown
as U+2581 in LM tokens).
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.service.beam import ArpaLM, beam_decode

ARPA = """\\data\\
ngram 1=3
ngram 2=3

\\1-grams:
-0.3\ta
-0.3\tb
-1.0\t▁

\\2-grams:
-2.0\ta b
-0.05\ta ▁
-0.05\t▁ b

\\end\\
"""

ITOS = ['<blank>', 'a', 'b', ' ']


def _logp(rows):
    return np.log(np.array(rows, dtype=np.float64))


class BeamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile('w', suffix='.arpa', delete=False, encoding='utf-8')
        self.tmp.write(ARPA)
        self.tmp.close()
        self.lm = ArpaLM(self.tmp.name)

    def tearDown(self):
        Path(self.tmp.name).unlink(missing_ok=True)

    def test_arpa_parsed(self):
        self.assertEqual(self.lm.max_order, 2)
        # log10 -0.05 -> natural log
        self.assertAlmostEqual(self.lm.logprob('▁', ('a',)), -0.05 * math.log(10))
        self.assertAlmostEqual(self.lm.logprob('b', ('a',)), -2.0 * math.log(10))

    def test_beam_beats_greedy_with_lm(self):
        logp = _logp([
            [0.01, 0.97, 0.01, 0.01],   # t0: 'a'
            [0.05, 1e-6, 0.50, 0.45],   # t1: 'b' slightly over ' '
            [0.05, 1e-6, 0.90, 0.05],   # t2: 'b'
        ])
        ids = logp.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != 0 and i != prev:
                out.append(ITOS[i])
            prev = i
        self.assertEqual(''.join(out), 'ab')  # greedy baseline
        self.assertEqual(beam_decode(logp, ITOS, self.lm, alpha=1.0, beta=1.5), 'a b')


if __name__ == '__main__':
    unittest.main()
