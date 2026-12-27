import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "pull_sunna_assets", ROOT / "scripts" / "pull_sunna_assets.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

WANTED = {name for _slug, names, _n in mod.SOURCES for name in names}


def make_downloads(tmp_path):
    downloads = {}
    for slug, names, _note in mod.SOURCES:
        d = tmp_path / slug.replace("/", "__")
        (d / "nested").mkdir(parents=True)
        for name in names:
            (d / "nested" / name).write_bytes(b"asset:" + name.encode())
        # decoys the pull must ignore
        (d / "asr_int8.onnx").write_bytes(b"int8")
        (d / "ckpt").mkdir(exist_ok=True)
        (d / "ckpt" / "best.pt").write_bytes(b"ckpt")
        downloads[slug] = d
    return downloads


def test_sources_match_manifest():
    manifest = json.loads(
        (ROOT / "release" / "sunna-v1-manifest.json").read_text())
    slugs = [s for s, _n, _note in mod.SOURCES]
    assert "sanjeeeeprai/main75v15br225-onnx-export" in slugs
    assert manifest["onnx"]["kaggle"].startswith(slugs[0])
    assert manifest["checkpoint"]["kaggle"] in slugs
    assert WANTED == {"asr_fp32.onnx", "asr_fp32.onnx.data",
                      "vocab.json", "lm.arpa", "lm_v3.arpa"}
    # never pull the wrong-mix / selflabel notebooks or best.pt
    assert not any("notebookd9c031c4b5" in s or "43-batch5" in s
                   for s in slugs)
    assert "best.pt" not in WANTED


def test_stage_copies_only_wanted(tmp_path):
    assets = tmp_path / "assets"
    done = mod.stage(make_downloads(tmp_path), assets)
    assert {n for n, _a in done} == WANTED
    assert all(a == "copied" for _n, a in done)
    assert {p.name for p in assets.iterdir()} == WANTED


def test_stage_skips_identical_and_refuses_differing(tmp_path):
    downloads = make_downloads(tmp_path)
    assets = tmp_path / "assets"
    mod.stage(downloads, assets)
    again = mod.stage(downloads, assets)
    assert all(a.startswith("skipped") for _n, a in again)
    (assets / "lm.arpa").write_bytes(b"tampered")
    with pytest.raises(FileExistsError):
        mod.stage(downloads, assets)
    mod.stage(downloads, assets, force=True)
    assert (assets / "lm.arpa").read_bytes() == b"asset:lm.arpa"


def test_find_unique_missing_and_ambiguous(tmp_path):
    with pytest.raises(FileNotFoundError):
        mod.find_unique(tmp_path, "lm.arpa")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "lm.arpa").write_bytes(b"1")
    (tmp_path / "b" / "lm.arpa").write_bytes(b"2")
    with pytest.raises(ValueError):
        mod.find_unique(tmp_path, "lm.arpa")


def test_credentials_presence_only(tmp_path):
    assert not mod.credentials_present(env={}, home=tmp_path)
    assert mod.credentials_present(
        env={"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, home=tmp_path)
    (tmp_path / ".kaggle").mkdir()
    (tmp_path / ".kaggle" / "kaggle.json").write_text("{}")
    assert mod.credentials_present(env={}, home=tmp_path)


def test_dry_run_downloads_nothing(tmp_path, capsys):
    rc = mod.main(["--dry-run", "--assets-dir", str(tmp_path / "a"),
                   "--work-dir", str(tmp_path / "w")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "kaggle kernels output sanjeeeeprai/71-weighted-average-main-v15br2" in out
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "w").exists()
