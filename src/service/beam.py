"""CTC prefix beam search with the char LM - a faithful port of the NB17
eval engine (built-in ARPA backoff scorer; the kenlm Python module cannot
build on modern Python, so the scorer parses lm.arpa directly).

NB17 verdict on the final (epoch-18) checkpoint: the shipped setting
alpha=0.6, beta=1.5 HOLDS on held-out code-mixed eval and improves NE/EN -
so beam + LM is the production decoder. Deploy needs lm.arpa (this scorer),
not lm.bin (that file is only for environments with a working kenlm).

LM tokens: characters, with space shown as U+2581 (same as NB17 cell 6).
"""
import math
from pathlib import Path

import numpy as np

SP = '▁'  # visible space token in the LM corpus
LN10 = math.log(10.0)
UNK_LP = math.log(1e-6)

ALPHA = 0.6   # shipped setting (NB17)
BETA = 1.5    # shipped word-insertion bonus (NB17)


class ArpaLM:
    """Backoff n-gram scorer over lm.arpa (log10 probs + backoff weights)."""

    def __init__(self, arpa_path: str):
        self.probs = {}   # token tuple -> (logprob_nat, backoff_nat or None)
        order = 0
        for line in Path(arpa_path).read_text(encoding='utf-8').splitlines():
            if line.startswith('\\') and '-grams:' in line:
                order = int(line[1:].split('-')[0])
                continue
            if not order or not line or line.startswith('\\'):
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            gram = tuple(parts[1].split(' '))
            bo = float(parts[2]) * LN10 if len(parts) > 2 and parts[2] else None
            self.probs[gram] = (float(parts[0]) * LN10, bo)
        if not self.probs:
            raise ValueError(f'no n-grams parsed from {arpa_path}')
        self.max_order = max(len(g) for g in self.probs)
        self._cache = {}

    def logprob(self, c_tok: str, ctx_toks: tuple) -> float:
        """Natural-log P(c_tok | ctx) with backoff (NB17 lm_logprob, verbatim logic)."""
        key = (c_tok, ctx_toks)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        ctx = list(ctx_toks)
        lp = 0.0
        while True:
            gram = tuple(ctx) + (c_tok,)
            h = self.probs.get(gram)
            if h is not None:
                lp += h[0]
                break
            if not ctx:
                h = self.probs.get((c_tok,))
                lp += h[0] if h is not None else UNK_LP
                break
            h = self.probs.get(tuple(ctx))
            if h is not None and h[1] is not None:
                lp += h[1]
            ctx = ctx[1:]
        self._cache[key] = lp
        return lp


def _tok(ch: str) -> str:
    return SP if ch == ' ' else ch


def beam_decode(logp: np.ndarray, itos, lm: ArpaLM,
                alpha: float = ALPHA, beta: float = BETA,
                width: int = 25, topk: int = 12) -> str:
    """Hannun-style prefix beam search (NB17 beam_decode, verbatim logic).

    logp: (T, V) natural-log probs, column 0 = blank.
    """
    NEG = -1e30
    beams = {'': [0.0, NEG, 0.0]}  # prefix -> [log pb, log pnb, lm score]
    for t in range(logp.shape[0]):
        frame = logp[t]
        cand = np.argsort(frame)[::-1][:topk]
        nxt = {}

        def add(pref, slot, val, lm_score):
            cur = nxt.get(pref)
            if cur is None:
                nxt[pref] = [NEG, NEG, lm_score]
                cur = nxt[pref]
            cur[slot] = float(np.logaddexp(cur[slot], val))
            if lm_score > cur[2]:
                cur[2] = lm_score

        for pref, (pb, pnb, lm_score) in beams.items():
            tot = float(np.logaddexp(pb, pnb))
            add(pref, 0, tot + float(frame[0]), lm_score)
            ctx = tuple(_tok(ch) for ch in pref[-(lm.max_order - 1):])
            for ci in cand:
                ci = int(ci)
                if ci == 0:
                    continue
                c = itos[ci]
                lp_c = float(frame[ci])
                if pref and c == pref[-1]:
                    add(pref, 1, pnb + lp_c, lm_score)
                    lm_add = alpha * lm.logprob(_tok(c), ctx) + (beta if c == ' ' else 0.0)
                    add(pref + c, 1, pb + lp_c, lm_score + lm_add)
                else:
                    lm_add = alpha * lm.logprob(_tok(c), ctx) + (beta if c == ' ' else 0.0)
                    add(pref + c, 1, tot + lp_c, lm_score + lm_add)
        ranked = sorted(nxt.items(),
                        key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1])) + kv[1][2],
                        reverse=True)
        beams = dict(ranked[:width])
    best_pref, _ = max(beams.items(),
                       key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1])) + kv[1][2])
    return best_pref
