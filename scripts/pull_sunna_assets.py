#!/usr/bin/env python3
"""Pull the frozen Sunna V1 ASR assets from their Kaggle notebook outputs.

Sources are pinned in release/sunna-v1-manifest.json / docs/deploy.md
section 3. This script downloads each notebook output with the Kaggle
CLI, copies ONLY the wanted files into the assets dir, then runs
scripts/verify_sunna_assets.py. It never reads or prints credential
values: it only checks that the kaggle CLI exists and that credentials
are present (env names or ~/.kaggle/kaggle.json), because putting
Kaggle credentials on the staging box is Meena's step.

Safety: an existing asset that differs from the pulled file is never
overwritten without --force; an identical one is skipped. Downloads
land in --work-dir and are left there for inspection/cleanup.

Usage:
    python3 scripts/pull_sunna_assets.py --dry-run
    python3 scripts/pull_sunna_assets.py [--assets-dir DIR]
                                         [--work-dir DIR] [--force]
Exit codes: 0 pulled + verified, 1 pull/stage/verify failure,
2 kaggle CLI or credentials missing (nothing downloaded).
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (kaggle kernel slug, wanted basenames in its output, what it is)
SOURCES = [
    ("sanjeeeeprai/main75v15br225-onnx-export",
     ["asr_fp32.onnx", "asr_fp32.onnx.data"],
     "Sunna V1 FP32 ONNX pair (new main export V2, manifest onnx.kaggle)"),
    ("sanjeeeeprai/71-weighted-average-main-v15br2",
     ["vocab.json"],
     "vocab, 127 tokens (frozen checkpoint output; best.pt not pulled)"),
    ("sanjeebrae/notebookc7fa75ee9e",
     ["lm.arpa"],
     "old LM (NB35 output, normal/english routing)"),
    ("sanjeebrae/notebook724be40b2c",
     ["lm_v3.arpa"],
     "lm_v3 (NB48 output, formal/mixed routing)"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_unique(root, basename):
    """Exactly one file named basename under root, else raise."""
    hits = sorted(p for p in Path(root).rglob(basename) if p.is_file())
    if not hits:
        raise FileNotFoundError(f"{basename}: not in downloaded output {root}")
    if len(hits) > 1:
        raise ValueError(
            f"{basename}: {len(hits)} matches under {root} "
            f"({', '.join(str(h) for h in hits)}); refusing to guess")
    return hits[0]


def stage(downloads, assets_dir, force=False):
    """Copy wanted files from {slug: download_dir} into assets_dir.

    Returns list of (basename, action) where action is copied/skipped.
    Raises on missing/ambiguous source or a differing existing asset
    without force. Nothing is deleted.
    """
    assets = Path(assets_dir)
    assets.mkdir(parents=True, exist_ok=True)
    done = []
    for slug, wanted, _note in SOURCES:
        src_dir = downloads[slug]
        for name in wanted:
            src = find_unique(src_dir, name)
            dest = assets / name
            if dest.is_file() and sha256(dest) == sha256(src):
                done.append((name, "skipped (identical)"))
                continue
            if dest.is_file() and not force:
                raise FileExistsError(
                    f"{dest} exists and differs from pulled {src}; "
                    "re-run with --force only if the pull is the frozen "
                    "V1 asset (verify_sunna_assets.py decides after)")
            shutil.copy2(src, dest)
            done.append((name, "copied"))
    return done


def credentials_present(env=None, home=None):
    env = os.environ if env is None else env
    if env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY"):
        return True
    home = Path.home() if home is None else Path(home)
    return (home / ".kaggle" / "kaggle.json").is_file()


def download_commands(work_dir):
    cmds = []
    for slug, _wanted, _note in SOURCES:
        dest = Path(work_dir) / slug.replace("/", "__")
        cmds.append((slug, dest,
                     ["kaggle", "kernels", "output", slug,
                      "-p", str(dest), "--force"]))
    return cmds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--assets-dir", default="/opt/nepvoice/assets/asr")
    ap.add_argument("--work-dir", default="/tmp/sunna-v1-pull")
    ap.add_argument("--force", action="store_true",
                    help="overwrite differing existing assets")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and commands, download nothing")
    args = ap.parse_args(argv)

    cmds = download_commands(args.work_dir)
    for slug, wanted, note in SOURCES:
        print(f"{slug}: {', '.join(wanted)}  ({note})")
    if args.dry_run:
        for _slug, _dest, cmd in cmds:
            print(" ".join(cmd))
        print(f"then stage into {args.assets_dir} and run "
              "scripts/verify_sunna_assets.py")
        return 0

    if shutil.which("kaggle") is None:
        print("FAIL: kaggle CLI not on PATH (pip install kaggle). "
              "Nothing downloaded.")
        return 2
    if not credentials_present():
        print("FAIL: no Kaggle credentials found (KAGGLE_USERNAME/"
              "KAGGLE_KEY env or ~/.kaggle/kaggle.json). Putting "
              "credentials on this box is Meena's step; this script "
              "never handles credential values. Nothing downloaded.")
        return 2

    downloads = {}
    for slug, dest, cmd in cmds:
        dest.mkdir(parents=True, exist_ok=True)
        print(f"downloading {slug} -> {dest}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL: {' '.join(cmd)}\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            return 1
        downloads[slug] = dest

    try:
        for name, action in stage(downloads, args.assets_dir, args.force):
            print(f"{action}: {name}")
    except (FileNotFoundError, ValueError, FileExistsError) as e:
        print(f"FAIL: {e}")
        return 1

    verify = [sys.executable, str(ROOT / "scripts" / "verify_sunna_assets.py"),
              "--assets-dir", args.assets_dir]
    print("running:", " ".join(verify))
    return subprocess.run(verify).returncode


if __name__ == "__main__":
    sys.exit(main())
