#!/usr/bin/env python3
"""Same-audio Sunna vs Whisper Large Turbo scorer (benchmark only).

Turbo is a measuring stick here, never a training or labeling source.
Both systems must transcribe the IDENTICAL audio rows; this script
refuses to score unless the id sets of refs / sunna / turbo match
exactly, so a beats-Turbo claim can never rest on different audio.

Inputs are JSONL, one {"id": ..., "text": ...} object per line.

Three scorings are reported, all corpus-level WER + CER:
  canon_both   headline. NB66 canon() applied to refs AND both hyps.
  exam_style   continuity with the routing exams (NB59/NB66): canon()
               on refs only, hyps raw. Sunna's exam WERs used this.
  punct_strip  sensitivity check: canon() + punctuation removed from
               refs and both hyps (Turbo emits punctuation, Sunna's
               vocab largely does not; this shows the claim does not
               depend on that asymmetry).

Claim rule (docs/sunna-v1-staging.md): public beats-Turbo wording only
if Sunna WER < Turbo WER under BOTH canon_both and punct_strip on the
same rows. exam_style is reported for continuity, never as the claim.

jiwer is used when installed (the exam notebooks use jiwer); otherwise
a stdlib Levenshtein fallback runs and the engine is named in output.
Never compare numbers across engines.

Usage:
    python3 benchmarks/same_audio_score.py \
        --refs refs.jsonl --sunna sunna.jsonl --turbo turbo.jsonl \
        --set-name normal-ne-val1000 --out results/same-audio.json
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ZW = dict.fromkeys([0x200C, 0x200D], None)


def canon(t: str) -> str:
    """Identical to NB66 canon() (which matches NB11)."""
    t = unicodedata.normalize("NFC", t).translate(ZW)
    t = t.replace("क़", "क़").replace("ख़", "ख़")
    t = t.replace("ग़", "ग़").replace("ज़", "ज़")
    t = t.replace("ड़", "ड़").replace("ढ़", "ढ़")
    t = t.replace("फ़", "फ़")
    t = "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in t)
    return re.sub(r"\s+", " ", t).strip()


def strip_punct(t: str) -> str:
    t = "".join(ch for ch in t if not unicodedata.category(ch).startswith("P"))
    return re.sub(r"\s+", " ", t).strip()


def load_jsonl(path: str) -> dict:
    rows = {}
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rid = str(row["id"])
        if rid in rows:
            raise SystemExit(f"{path}:{lineno}: duplicate id {rid!r}")
        rows[rid] = str(row["text"])
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def _lev(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _builtin(refs: list, hyps: list) -> tuple:
    w_err = sum(_lev(r.split(), h.split()) for r, h in zip(refs, hyps))
    w_tot = sum(len(r.split()) for r in refs)
    c_err = sum(_lev(list(r), list(h)) for r, h in zip(refs, hyps))
    c_tot = sum(len(r) for r in refs)
    return (c_err / c_tot if c_tot else None,
            w_err / w_tot if w_tot else None)


def score(refs: list, hyps: list) -> tuple:
    """Return (cer, wer, engine). jiwer first, matching the exams."""
    try:
        import jiwer  # type: ignore
        return float(jiwer.cer(refs, hyps)), float(jiwer.wer(refs, hyps)), "jiwer"
    except Exception:
        cer, wer = _builtin(refs, hyps)
        return cer, wer, "builtin-levenshtein"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refs", required=True)
    ap.add_argument("--sunna", required=True)
    ap.add_argument("--turbo", required=True)
    ap.add_argument("--set-name", default="unnamed")
    ap.add_argument("--out")
    args = ap.parse_args()

    refs_d = load_jsonl(args.refs)
    sunna_d = load_jsonl(args.sunna)
    turbo_d = load_jsonl(args.turbo)
    ids = sorted(refs_d)
    for name, d in (("sunna", sunna_d), ("turbo", turbo_d)):
        if sorted(d) != ids:
            missing = sorted(set(ids) - set(d))[:5]
            extra = sorted(set(d) - set(ids))[:5]
            raise SystemExit(
                f"id mismatch: {name} vs refs "
                f"(missing {missing}, extra {extra}); same-audio only")
    empty_refs = [i for i in ids if not canon(refs_d[i])]
    if empty_refs:
        raise SystemExit(f"empty refs after canon: {empty_refs[:5]}")

    variants = {
        "canon_both": (lambda t: canon(t), lambda t: canon(t)),
        "exam_style": (lambda t: canon(t), lambda t: t),
        "punct_strip": (lambda t: strip_punct(canon(t)),
                        lambda t: strip_punct(canon(t))),
    }
    result = {"set": args.set_name, "n": len(ids), "scorings": {}}
    for vname, (ref_fn, hyp_fn) in variants.items():
        refs = [ref_fn(refs_d[i]) for i in ids]
        entry = {}
        for sysname, d in (("sunna", sunna_d), ("turbo", turbo_d)):
            hyps = [hyp_fn(d[i]) for i in ids]
            cer, wer, engine = score(refs, hyps)
            entry[sysname] = {"cer": round(cer, 4), "wer": round(wer, 4)}
            entry["engine"] = engine
        entry["wer_delta_sunna_minus_turbo"] = round(
            entry["sunna"]["wer"] - entry["turbo"]["wer"], 4)
        result["scorings"][vname] = entry

    cb = result["scorings"]["canon_both"]["wer_delta_sunna_minus_turbo"]
    ps = result["scorings"]["punct_strip"]["wer_delta_sunna_minus_turbo"]
    result["claim_supported"] = bool(cb < 0 and ps < 0)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
