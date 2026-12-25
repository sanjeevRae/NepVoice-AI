import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "verify_sunna_assets", ROOT / "scripts" / "verify_sunna_assets.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

MANIFEST = {"checkpoint": {"vocab_tokens": 127,
                           "sha256_16": "28fa0a9a2c678e6f"}}


def make_assets(tmp_path, lm_v3=b"\\data\\\n\\1-grams:\n-1.0\tword\n",
                vocab_tokens=127, with_data=True):
    (tmp_path / "asr_fp32.onnx").write_bytes(b"x" * 1_800_000)
    if with_data:
        # sparse-ish: write real bytes so size checks see ~228 MB total
        with open(tmp_path / "asr_fp32.onnx.data", "wb") as f:
            f.seek(228_000_000 - 1)
            f.write(b"\0")
    (tmp_path / "vocab.json").write_text(
        json.dumps({"itos": [str(i) for i in range(vocab_tokens)]}))
    (tmp_path / "lm.arpa").write_bytes(
        b"\\data\\\n\\1-grams:\n-2.0\tother\n")
    if lm_v3 is not None:
        (tmp_path / "lm_v3.arpa").write_bytes(lm_v3)
    return tmp_path


def statuses(results):
    return {r["name"]: r["status"] for r in results}


def test_good_assets_pass(tmp_path):
    results, ok = mod.check_assets(make_assets(tmp_path), MANIFEST)
    assert ok, results
    assert statuses(results)["lm_pair_distinct"] == "ok"
    assert statuses(results)["best.pt"] == "note"


def test_missing_lm_v3_fails(tmp_path):
    results, ok = mod.check_assets(make_assets(tmp_path, lm_v3=None),
                                   MANIFEST)
    assert not ok
    assert statuses(results)["lm_v3.arpa"] == "FAIL"


def test_same_lm_copied_twice_fails(tmp_path):
    same = b"\\data\\\n\\1-grams:\n-2.0\tother\n"
    results, ok = mod.check_assets(make_assets(tmp_path, lm_v3=same),
                                   MANIFEST)
    assert not ok
    assert statuses(results)["lm_pair_distinct"] == "FAIL"


def test_wrong_vocab_and_missing_sidecar_fail(tmp_path):
    results, ok = mod.check_assets(
        make_assets(tmp_path, vocab_tokens=100, with_data=False), MANIFEST)
    assert not ok
    s = statuses(results)
    assert s["vocab.json"] == "FAIL"
    assert s["asr_fp32.onnx.data"] == "FAIL"


def test_wrong_best_pt_fails_matching_passes(tmp_path):
    make_assets(tmp_path)
    (tmp_path / "best.pt").write_bytes(b"not the frozen checkpoint")
    results, ok = mod.check_assets(tmp_path, MANIFEST)
    assert not ok
    assert statuses(results)["best.pt"] == "FAIL"

    good = b"frozen"
    manifest = {"checkpoint": {
        "vocab_tokens": 127,
        "sha256_16": hashlib.sha256(good).hexdigest()[:16]}}
    (tmp_path / "best.pt").write_bytes(good)
    results, ok = mod.check_assets(tmp_path, manifest)
    assert ok, results
    assert statuses(results)["best.pt"] == "ok"
