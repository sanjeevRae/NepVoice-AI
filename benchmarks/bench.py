#!/usr/bin/env python3
"""NepVoice AI benchmark harness.

Runs a model command against a manifest of test audio and measures the
numbers that decide model selection for the production target
(2 vCPU / 8 GB RAM / no GPU, one phone call):

  * wall time and real-time factor (RTF = processing time / audio time)
  * peak RSS of the child process tree
  * WER per category (ne / en / mixed / phone), when references and
    hypotheses are available

No model is selected on size alone. Selection is by measured
WER + RTF + RAM on the simulated target (see docs/OPTIMIZATION.md).

Usage
-----
Per-utterance mode (command contains ``{audio}``; it is run once per
manifest row and its stdout is taken as the hypothesis transcript)::

    python3 bench.py --manifest test.jsonl --label asr-80m-int8 \\
        --cpus 2 --mem-limit-gb 8 --out results/run1.json -- \\
        python3 infer.py --model student80m.onnx {audio}

Whole-manifest mode (command has no ``{audio}``; it is run once, timed
as a whole, and hypotheses are read from ``--hypotheses`` if given)::

    python3 bench.py --manifest test.jsonl --label brain-q4 \\
        --hypotheses hyps.jsonl -- true

Manifest format (JSON Lines, one object per line)::

    {"id": "ne_001", "audio": "/path/a.wav", "category": "ne",
     "reference": "मेरो नाम ...", "duration_sec": 3.2}

``duration_sec`` is optional: for WAV files it is read from the file
header when omitted. Rows without a known duration are excluded from
RTF totals (and counted in ``unknown_duration``).

Hypotheses file format (JSON Lines)::

    {"id": "ne_001", "hypothesis": "..."}

Only the Python standard library is required. ``jiwer`` is used for WER
when installed; otherwise a built-in word-level Levenshtein WER is used
and the engine is recorded in the results. ``psutil`` is not required:
peak RSS is sampled from /proc on Linux, with a ``resource``-module
fallback elsewhere.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shlex
import subprocess
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_CATEGORIES = ("ne", "en", "mixed", "phone")
POLL_INTERVAL_SEC = 0.01


# --------------------------------------------------------------------------
# Manifest / hypotheses loading
# --------------------------------------------------------------------------

def wav_duration_sec(path: str) -> float | None:
    """Duration of a WAV file from its header, or None if unreadable."""
    try:
        with wave.open(path, "rb") as w:
            rate = w.getframerate()
            if rate:
                return w.getnframes() / float(rate)
    except (wave.Error, OSError, EOFError):
        return None
    return None


def load_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if "audio" not in row or "category" not in row:
                raise SystemExit(
                    f"{path}:{lineno}: each row needs at least 'audio' and 'category'"
                )
            row.setdefault("id", Path(row["audio"]).stem)
            if row.get("duration_sec") is None:
                row["duration_sec"] = wav_duration_sec(row["audio"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: manifest is empty")
    return rows


def load_hypotheses(path: Path) -> dict[str, str]:
    hyps: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = row.get("id") or row.get("audio")
            if key is not None and "hypothesis" in row:
                hyps[str(key)] = row["hypothesis"]
    return hyps


# --------------------------------------------------------------------------
# WER (jiwer when available, stdlib fallback otherwise)
# --------------------------------------------------------------------------

def _levenshtein_words(ref: list[str], hyp: list[str]) -> int:
    """Word-level edit distance (substitutions + deletions + insertions)."""
    dp = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(hyp, 1):
            cur = dp[j]
            dp[j] = min(
                dp[j] + 1,               # deletion
                dp[j - 1] + 1,           # insertion
                prev + (0 if rw == hw else 1),  # substitution / match
            )
            prev = cur
    return dp[len(hyp)]


def wer_pairs(pairs: list[tuple[str, str]]) -> tuple[float | None, str]:
    """Overall WER for (reference, hypothesis) pairs and the engine used.

    Prefers jiwer; falls back to the built-in implementation so the
    harness works on a bare Python install. Returns (None, engine) when
    there are no pairs or the references contain no words.
    """
    if not pairs:
        return None, "none"
    try:
        import jiwer  # type: ignore

        refs = [r for r, _ in pairs]
        hyps = [h for _, h in pairs]
        return float(jiwer.wer(refs, hyps)), "jiwer"
    except ImportError:
        errors = 0
        words = 0
        for ref, hyp in pairs:
            r, h = ref.split(), hyp.split()
            errors += _levenshtein_words(r, h)
            words += len(r)
        if words == 0:
            return None, "builtin-levenshtein"
        return errors / words, "builtin-levenshtein"


# --------------------------------------------------------------------------
# Process running with peak-RSS sampling
# --------------------------------------------------------------------------

def _proc_tree_rss_kb(root_pid: int) -> int:
    """Current RSS (KB) of a process and its descendants, via /proc."""
    children: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    try:
        pids = [int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit()]
    except OSError:
        return 0
    for pid in pids:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            # comm may contain spaces/parens; fields after the last ')':
            # field 4 overall is ppid -> index 1 of the remainder.
            rest = stat.rsplit(")", 1)[1].split()
            ppid = int(rest[1])
            statm = Path(f"/proc/{pid}/statm").read_text().split()
            resident_pages = int(statm[1])
            children.setdefault(ppid, []).append(pid)
            rss[pid] = resident_pages * os.sysconf("SC_PAGE_SIZE") // 1024
        except (OSError, ValueError, IndexError):
            continue
    total, stack = 0, [root_pid]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0)
        stack.extend(children.get(pid, []))
    return total


def run_timed(cmd: list[str], mem_limit_gb: float | None,
              enforce_mem: bool) -> dict:
    """Run cmd once; return wall time, peak RSS and captured stdout.

    Memory limiting: when ``enforce_mem`` is set on Linux/POSIX, the
    child gets RLIMIT_AS = mem_limit_gb. That is a virtual-memory cap
    and can break runtimes that reserve large address space (ONNX,
    llama.cpp), so it is opt-in; by default the limit is recorded and
    peak RSS is checked against it instead.
    """
    preexec = None
    if enforce_mem and mem_limit_gb and os.name == "posix":
        limit_bytes = int(mem_limit_gb * (1024 ** 3))

        def _limit() -> None:  # runs in the child before exec
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

        preexec = _limit

    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, preexec_fn=preexec,
    )
    peak_kb = 0
    while proc.poll() is None:
        if platform.system() == "Linux":
            peak_kb = max(peak_kb, _proc_tree_rss_kb(proc.pid))
        time.sleep(POLL_INTERVAL_SEC)
    stdout, stderr = proc.communicate()
    wall = time.perf_counter() - start

    if platform.system() != "Linux":
        # ru_maxrss is in bytes on macOS, KB on other POSIX systems.
        # It covers children only, and is the largest single child's
        # peak rather than a tree sum.
        ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak_kb = ru // 1024 if platform.system() == "Darwin" else ru
    elif peak_kb == 0:
        peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

    return {
        "wall_sec": round(wall, 4),
        "peak_rss_mb": round(peak_kb / 1024.0, 2),
        "returncode": proc.returncode,
        "stdout": stdout.strip(),
        "stderr_tail": stderr.strip()[-500:],
    }


def with_cpu_pin(cmd: list[str], cpus: int | None) -> list[str]:
    """Prefix cmd with taskset pinning to the first ``cpus`` cores."""
    if cpus and platform.system() == "Linux":
        taskset = "/usr/bin/taskset"
        if Path(taskset).exists():
            return [taskset, "-c", ",".join(str(i) for i in range(cpus))] + cmd
        print(f"warning: taskset not found; running without CPU pinning",
              file=sys.stderr)
    return cmd


# --------------------------------------------------------------------------
# Main benchmark run
# --------------------------------------------------------------------------

def run_benchmark(args: argparse.Namespace) -> dict:
    rows = load_manifest(Path(args.manifest))
    cmd_template: list[str] = args.command
    per_file = any("{audio}" in part for part in cmd_template)
    file_hyps: dict[str, str] = {}
    if args.hypotheses:
        file_hyps = load_hypotheses(Path(args.hypotheses))

    results_rows: list[dict] = []
    total_wall = 0.0
    peak_rss_mb = 0.0

    if per_file:
        for row in rows:
            cmd = [part.replace("{audio}", row["audio"]) for part in cmd_template]
            cmd = with_cpu_pin(cmd, args.cpus)
            run = run_timed(cmd, args.mem_limit_gb, args.enforce_mem_limit)
            total_wall += run["wall_sec"]
            peak_rss_mb = max(peak_rss_mb, run["peak_rss_mb"])
            hyp = (file_hyps.get(row["id"]) or file_hyps.get(row["audio"])
                   or (run["stdout"].splitlines()[-1]
                       if run["stdout"] else ""))
            results_rows.append({
                "id": row["id"], "audio": row["audio"],
                "category": row["category"],
                "duration_sec": row.get("duration_sec"),
                "wall_sec": run["wall_sec"],
                "rtf": (round(run["wall_sec"] / row["duration_sec"], 4)
                        if row.get("duration_sec") else None),
                "peak_rss_mb": run["peak_rss_mb"],
                "returncode": run["returncode"],
                "reference": row.get("reference"),
                "hypothesis": hyp or None,
            })
    else:
        cmd = with_cpu_pin(list(cmd_template), args.cpus)
        run = run_timed(cmd, args.mem_limit_gb, args.enforce_mem_limit)
        total_wall = run["wall_sec"]
        peak_rss_mb = run["peak_rss_mb"]
        for row in rows:
            results_rows.append({
                "id": row["id"], "audio": row["audio"],
                "category": row["category"],
                "duration_sec": row.get("duration_sec"),
                "wall_sec": None, "rtf": None,
                "peak_rss_mb": None,
                "returncode": run["returncode"],
                "reference": row.get("reference"),
                "hypothesis": file_hyps.get(row["id"])
                or file_hyps.get(row["audio"]),
            })

    # Aggregate per category and overall.
    def aggregate(subset: list[dict]) -> dict:
        audio_sec = sum(r["duration_sec"] or 0 for r in subset)
        wall_sec = sum(r["wall_sec"] or 0 for r in subset) or None
        pairs = [(r["reference"], r["hypothesis"]) for r in subset
                 if r.get("reference") is not None and r.get("hypothesis")]
        wer, engine = wer_pairs(pairs)
        return {
            "n": len(subset),
            "audio_sec": round(audio_sec, 3),
            "wall_sec": round(wall_sec, 4) if wall_sec else None,
            "rtf": (round(wall_sec / audio_sec, 4)
                    if wall_sec and audio_sec else None),
            "wer": round(wer, 4) if wer is not None else None,
            "wer_pairs": len(pairs),
            "wer_engine": engine if pairs else "none",
        }

    categories = sorted({r["category"] for r in results_rows})
    per_category = {
        cat: aggregate([r for r in results_rows if r["category"] == cat])
        for cat in categories
    }
    overall = aggregate(results_rows)
    if not per_file:
        audio_total = overall["audio_sec"]
        overall["wall_sec"] = round(total_wall, 4)
        overall["rtf"] = (round(total_wall / audio_total, 4)
                           if audio_total else None)

    mem_ok = None
    if args.mem_limit_gb:
        mem_ok = peak_rss_mb <= args.mem_limit_gb * 1024

    return {
        "schema_version": 1,
        "label": args.label or "unnamed-run",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(shlex.quote(c) for c in cmd_template),
        "mode": "per-file" if per_file else "whole-manifest",
        "environment": {
            "platform": platform.platform(),
            "host_cpus": os.cpu_count(),
            "pinned_cpus": args.cpus,
            "mem_limit_gb": args.mem_limit_gb,
            "mem_limit_enforced": bool(args.enforce_mem_limit
                                       and args.mem_limit_gb),
            "note": ("Simulated target: pin with --cpus 2 and record "
                     "--mem-limit-gb 8. RLIMIT enforcement is opt-in "
                     "(--enforce-mem-limit) because virtual-memory caps "
                     "can break ONNX / llama.cpp runtimes."),
        },
        "manifest": str(args.manifest),
        "totals": {
            "files": len(rows),
            "audio_sec": overall["audio_sec"],
            "wall_sec": overall["wall_sec"],
            "rtf": overall["rtf"],
            "peak_rss_mb": peak_rss_mb,
            "within_mem_limit": mem_ok,
            "unknown_duration": sum(1 for r in rows
                                    if not r.get("duration_sec")),
            "wer": overall["wer"],
            "wer_engine": overall["wer_engine"],
        },
        "per_category": per_category,
        "rows": results_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench.py",
        description="NepVoice AI benchmark harness: measures wall time, "
                    "real-time factor, peak RSS and per-category WER of a "
                    "model command against a test-audio manifest.",
        epilog="Example: bench.py --manifest test.jsonl --cpus 2 "
               "--mem-limit-gb 8 --out results/run.json -- "
               "python3 infer.py {audio}",
    )
    parser.add_argument("--manifest", required=True,
                        help="JSONL manifest: {id, audio, category, "
                             "reference?, duration_sec?}")
    parser.add_argument("--label", default=None,
                        help="run label recorded in the results JSON")
    parser.add_argument("--cpus", type=int, default=None,
                        help="pin the command to the first N CPUs with "
                             "taskset (Linux). Use 2 for the target.")
    parser.add_argument("--mem-limit-gb", type=float, default=None,
                        help="memory budget in GB (target: 8). Recorded "
                             "and checked against peak RSS; see "
                             "--enforce-mem-limit for a hard cap.")
    parser.add_argument("--enforce-mem-limit", action="store_true",
                        help="also set RLIMIT_AS to --mem-limit-gb in "
                             "the child (POSIX). Opt-in: virtual-memory "
                             "caps can break ONNX / llama.cpp runtimes.")
    parser.add_argument("--hypotheses", default=None,
                        help="JSONL hypotheses file: {id, hypothesis}. "
                             "Needed for WER in whole-manifest mode; in "
                             "per-file mode stdout is used when no entry "
                             "matches.")
    parser.add_argument("--out", default=None,
                        help="write the full results JSON here "
                             "(convention: benchmarks/results/<run>.json)")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="command to benchmark, after '--'. Use "
                             "{audio} in it for per-file mode.")
    args = parser.parse_args(argv)

    # argparse.REMAINDER keeps a leading '--' separator on some versions.
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("no command given; put the command after '--'")
    if not args.command:
        parser.error("no command given; put the command after '--'")

    results = run_benchmark(args)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    t = results["totals"]
    print(f"label:        {results['label']}")
    print(f"mode:         {results['mode']}")
    print(f"files:        {t['files']}  audio: {t['audio_sec']}s")
    print(f"wall:         {t['wall_sec']}s  RTF: {t['rtf']}")
    print(f"peak RSS:     {t['peak_rss_mb']} MB"
          + ("" if t["within_mem_limit"] is None else
             f"  (within {args.mem_limit_gb} GB limit: "
             f"{t['within_mem_limit']})"))
    if t["wer"] is not None:
        print(f"WER overall:  {t['wer']}  (engine: {t['wer_engine']})")
        for cat, agg in results["per_category"].items():
            if agg["wer"] is not None:
                print(f"  WER {cat:<7} {agg['wer']}  "
                      f"(n={agg['wer_pairs']}, RTF {agg['rtf']})")
    if args.out:
        print(f"results:      {args.out}")
    failed = [r for r in results["rows"] if r["returncode"] not in (0, None)]
    if failed:
        print(f"warning: {len(failed)} run(s) exited non-zero",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
