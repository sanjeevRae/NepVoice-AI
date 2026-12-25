import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "same_audio_score", ROOT / "benchmarks" / "same_audio_score.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")
    return str(path)


def run(tmp_path, refs, sunna, turbo):
    return subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "same_audio_score.py"),
         "--refs", write_jsonl(tmp_path / "refs.jsonl", refs),
         "--sunna", write_jsonl(tmp_path / "sunna.jsonl", sunna),
         "--turbo", write_jsonl(tmp_path / "turbo.jsonl", turbo),
         "--set-name", "test"],
        capture_output=True, text=True)


def test_canon_matches_nb66_rules():
    assert mod.canon("क़") == "क़"          # nukta decomposition
    assert mod.canon("Hello  WORLD") == "hello world"
    assert mod.canon("a\u200db") == "ab"   # zero-width joiner dropped


def test_identical_hyps_score_zero_and_no_claim(tmp_path):
    rows = [{"id": "1", "text": "नेपाल राम्रो छ"},
            {"id": "2", "text": "hello world"}]
    proc = run(tmp_path, rows, rows, rows)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["n"] == 2
    assert out["scorings"]["canon_both"]["sunna"]["wer"] == 0.0
    assert out["claim_supported"] is False  # tie is not a win


def test_punctuation_alone_cannot_support_claim(tmp_path):
    refs = [{"id": "1", "text": "नेपाल राम्रो छ"}]
    sunna = [{"id": "1", "text": "नेपाल राम्रो छ"}]
    turbo = [{"id": "1", "text": "नेपाल राम्रो छ।"}]  # only a danda extra
    proc = run(tmp_path, refs, sunna, turbo)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["scorings"]["punct_strip"]["wer_delta_sunna_minus_turbo"] == 0.0
    assert out["claim_supported"] is False


def test_real_word_win_supports_claim(tmp_path):
    refs = [{"id": "1", "text": "नेपाल राम्रो छ"},
            {"id": "2", "text": "म घर जान्छु"}]
    sunna = [dict(r) for r in refs]
    turbo = [{"id": "1", "text": "नेपाल नराम्रो छ"},
             {"id": "2", "text": "म घर जान्छु।"}]
    proc = run(tmp_path, refs, sunna, turbo)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["scorings"]["canon_both"]["wer_delta_sunna_minus_turbo"] < 0
    assert out["scorings"]["punct_strip"]["wer_delta_sunna_minus_turbo"] < 0
    assert out["claim_supported"] is True


def test_id_mismatch_refused(tmp_path):
    refs = [{"id": "1", "text": "a b"}, {"id": "2", "text": "c d"}]
    sunna = [{"id": "1", "text": "a b"}]  # row 2 missing: different audio
    turbo = [dict(r) for r in refs]
    proc = run(tmp_path, refs, sunna, turbo)
    assert proc.returncode != 0
    assert "id mismatch" in proc.stderr


def test_duplicate_id_refused(tmp_path):
    refs = [{"id": "1", "text": "a b"}, {"id": "1", "text": "a b"}]
    proc = run(tmp_path, refs, refs[:1], refs[:1])
    assert proc.returncode != 0
    assert "duplicate id" in proc.stderr
