"""Bridge to the vendored PAWP-TTS phoneme frontend (author's package).

Runs as a persistent subprocess of the service, JSON-lines over stdio:
    in : {"text": "..."}
    out: {"phoneme_ids": [...], "lang_ids": [...], "stress_ids": [...],
          "boundary_flags": [[ws, we, ss, pb], ...], "symbols": [...],
          "route": "ne" | "en", "normalized": "..."}
    or : {"error": "..."}

The frontend is Firojpaudel/PAWP_TTS @ 4c61307e (Apache 2.0), fetched fresh
into vendor/pawp with Meena's approval (2026-12-10) and kept OUT of this
codebase: the bridge only needs NEPVOICE_PAWP_SRC to point at its src/ dir.
The phonemizer itself is pure Python; its English adapter additionally needs
libespeak-ng (or the espeak-ng CLI) on the host for out-of-lexicon words.

Language ids follow the author's mapping: SHARED 0, EN 1, NE 2, MIXED 3.
Route picks the folded monolingual graph pair: NE wins ties (Devanagari is
the primary deployment language); MIXED tokens count toward NE.
"""
import json
import os
import sys


def _load_frontend():
    src = os.environ.get('NEPVOICE_PAWP_SRC', '')
    if not src or not os.path.isdir(src):
        raise RuntimeError(f'NEPVOICE_PAWP_SRC is not a directory: {src!r}')
    sys.path.insert(0, src)
    from pawp_tts.application.frontend_service import PhonemizeUtteranceUseCase
    from pawp_tts.domain.entities.models import LanguageCode  # noqa: F401
    from pawp_tts.infrastructure.frontend.english_adapter import EnglishEspeakG2PAdapter
    from pawp_tts.infrastructure.frontend.nepali_adapter import NepaliRuleG2PAdapter
    return PhonemizeUtteranceUseCase(EnglishEspeakG2PAdapter(), NepaliRuleG2PAdapter())


_LANG_ID = {'shared': 0, 'en': 1, 'ne': 2, 'mixed': 3}


def phonemize(frontend, text: str) -> dict:
    seq = frontend.execute(text)
    phoneme_ids, lang_ids, stress_ids, flags = [], [], [], []
    ne_score = en_score = 0
    for t in seq.tokens:
        lang = str(t.language)
        phoneme_ids.append(int(t.token_id))
        lang_ids.append(_LANG_ID[lang])
        stress_ids.append(min(int(t.stress), 3))
        flags.append([1.0 if t.is_word_start else 0.0,
                      1.0 if t.is_word_end else 0.0,
                      1.0 if t.is_syllable_start else 0.0,
                      1.0 if t.is_phrase_break else 0.0])
        if t.symbol not in ('<bos>', '<eos>'):
            if lang in ('ne', 'mixed'):
                ne_score += 1
            elif lang == 'en':
                en_score += 1
    return {
        'phoneme_ids': phoneme_ids,
        'lang_ids': lang_ids,
        'stress_ids': stress_ids,
        'boundary_flags': flags,
        'symbols': [t.symbol for t in seq.tokens],
        'route': 'ne' if ne_score >= en_score and ne_score > 0 else 'en',
        'normalized': seq.normalized_text,
    }


def main() -> int:
    try:
        frontend = _load_frontend()
    except Exception as e:
        print(json.dumps({'error': f'frontend load failed: {type(e).__name__}: {e}'}),
              flush=True)
        return 1
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            out = phonemize(frontend, str(req.get('text', '')))
        except Exception as e:
            out = {'error': f'{type(e).__name__}: {e}'}
        print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
