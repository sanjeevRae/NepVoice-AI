#!/usr/bin/env python3
"""Verify pulled Sunna V1 ASR assets against release/sunna-v1-manifest.json.

Run on the staging box after artifacts land in the assets dir
(docs/deploy.md section 3, docs/sunna-v1-staging.md section 2 step 1),
before starting the service. Catches the silent-degrade cases:
missing lm_v3.arpa (formal/mixed routing falls back to single LM),
the same LM file copied under both names, wrong vocab, an ONNX graph
without its .data sidecar, and a best.pt that is not the frozen
checkpoint. Exit 0 = all required checks pass, 1 = a FAIL line printed.

Usage:
    python3 scripts/verify_sunna_assets.py [--assets-dir DIR]
                                           [--manifest PATH] [--json]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Manifest: FP32 pair output total 230.02 MB (graph 1.8 MB + .data).
# MB definition in the export log is unknown, so size is a wide sanity
# band, not an exact gate; presence + non-empty + smoke CER are the gates.
ONNX_PAIR_MB_BAND = (180.0, 300.0)


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def check_assets(assets_dir, manifest):
    """Return (results, ok). results: list of dicts name/status/detail."""
    assets = Path(assets_dir)
    results = []

    def add(name, status, detail):
        results.append({"name": name, "status": status, "detail": detail})

    # ONNX pair: graph + sidecar must travel together.
    onnx = assets / "asr_fp32.onnx"
    data = assets / "asr_fp32.onnx.data"
    for p in (onnx, data):
        if not p.is_file():
            add(p.name, "FAIL", f"missing in {assets}")
        elif p.stat().st_size == 0:
            add(p.name, "FAIL", "empty file")
        else:
            add(p.name, "ok", f"{p.stat().st_size / 1e6:.2f} MB")
    if onnx.is_file() and data.is_file():
        total_mb = (onnx.stat().st_size + data.stat().st_size) / 1e6
        lo, hi = ONNX_PAIR_MB_BAND
        if lo <= total_mb <= hi:
            add("onnx_pair_size", "ok",
                f"{total_mb:.2f} MB (manifest total 230.02 MB)")
        else:
            add("onnx_pair_size", "FAIL",
                f"{total_mb:.2f} MB, outside {lo:.0f}-{hi:.0f} MB band "
                "around manifest 230.02 MB; wrong export or truncated pull")

    # Vocab: token count must match the frozen checkpoint.
    vocab = assets / "vocab.json"
    want_tokens = manifest.get("checkpoint", {}).get("vocab_tokens")
    if not vocab.is_file():
        add("vocab.json", "FAIL", f"missing in {assets}")
    else:
        try:
            itos = json.loads(vocab.read_text(encoding="utf-8"))["itos"]
        except Exception as e:  # unreadable vocab = fail, not a crash
            add("vocab.json", "FAIL", f"unparseable: {e}")
        else:
            if want_tokens is not None and len(itos) != want_tokens:
                add("vocab.json", "FAIL",
                    f"{len(itos)} tokens, manifest says {want_tokens}")
            else:
                add("vocab.json", "ok", f"{len(itos)} tokens")

    # Both LMs present, ARPA-shaped, and not the same file twice.
    lm_hashes = {}
    for name in ("lm.arpa", "lm_v3.arpa"):
        p = assets / name
        if not p.is_file():
            add(name, "FAIL",
                f"missing in {assets}; routed alpha/beta will NOT be in "
                "effect for its modes (single-LM fallback)")
            continue
        if p.stat().st_size == 0:
            add(name, "FAIL", "empty file")
            continue
        head = p.read_bytes()[:65536]
        if b"\\data\\" not in head and b"\\1-grams:" not in head:
            add(name, "FAIL", "no ARPA \\data\\ / \\1-grams: header in "
                              "first 64 KB; wrong file?")
            continue
        lm_hashes[name] = sha256_16(p)
        add(name, "ok", f"{p.stat().st_size / 1e6:.2f} MB "
                        f"sha256_16 {lm_hashes[name]}")
    if len(lm_hashes) == 2 and len(set(lm_hashes.values())) == 1:
        add("lm_pair_distinct", "FAIL",
            "lm.arpa and lm_v3.arpa are identical files; formal/mixed "
            "routing would silently use the old LM")
    elif len(lm_hashes) == 2:
        add("lm_pair_distinct", "ok", "old LM and lm_v3 differ")

    # Checkpoint is not shipped to staging (ONNX is), but if a best.pt
    # was pulled alongside, it must be the frozen one.
    ckpt = assets / "best.pt"
    want_sha = manifest.get("checkpoint", {}).get("sha256_16")
    if ckpt.is_file():
        got = sha256_16(ckpt)
        if want_sha and got != want_sha:
            add("best.pt", "FAIL",
                f"sha256_16 {got}, manifest frozen checkpoint {want_sha}")
        else:
            add("best.pt", "ok", f"sha256_16 {got} matches manifest")
    else:
        add("best.pt", "note", "not present (fine: staging ships ONNX)")

    ok = all(r["status"] != "FAIL" for r in results)
    return results, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--assets-dir", default="/opt/nepvoice/assets/asr")
    ap.add_argument("--manifest",
                    default=str(ROOT / "release" / "sunna-v1-manifest.json"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    results, ok = check_assets(args.assets_dir, manifest)
    if args.json:
        print(json.dumps({"ok": ok, "assets_dir": args.assets_dir,
                          "results": results}, indent=1))
    else:
        for r in results:
            print(f"{r['status'].upper():4s} {r['name']}: {r['detail']}")
        print("PASS: assets match Sunna V1 manifest" if ok
              else "FAIL: do not start staging until FAIL lines are fixed")
        if ok:
            a = args.assets_dir.rstrip("/")
            print(f"export NEPVOICE_ASR_ONNX={a}/asr_fp32.onnx")
            print(f"export NEPVOICE_VOCAB={a}/vocab.json")
            print(f"export NEPVOICE_LM_ARPA={a}/lm.arpa")
            print(f"export NEPVOICE_LM_V3_ARPA={a}/lm_v3.arpa")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
