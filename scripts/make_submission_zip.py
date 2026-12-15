"""Build the course submission zip, Team115.FinalProject.zip: the committed project, the final report
PDF at the top level, the presentation slot, and the datasets, optionally with the fine-tuned
checkpoints and the local LLM weights so the demo runs with no downloads.

    python scripts/make_submission_zip.py                       # code + results + data + report (~15 MB)
    python scripts/make_submission_zip.py --with-checkpoints    # + checkpoints/ (encoder weights)
    python scripts/make_submission_zip.py --with-ollama-models  # + local LLM weights (~18 GB)

Only files tracked by git go in (so .env, API keys, caches and logs never do), plus data/ (BC5CDR,
NCBI-disease, learning-curve subsets). Output: dist/Team115.FinalProject.zip
"""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Team115.FinalProject"                    # course naming rule: teamNo.FinalProject.zip
REPORT = ROOT / "report" / "Team115_FinalReport.pdf"
OLLAMA_DIR = Path.home() / ".ollama" / "models"
# model files are already compressed; storing them avoids hours of pointless deflating
STORE_SUFFIXES = (".safetensors", ".bin", ".pt")


def tracked_files():
    """Files tracked by git (so ignored files such as .env never get zipped)."""
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode().split("\0") if p]


def local_llm_models():
    """Ollama model names used by local test runs (from their meta files)."""
    names = set()
    for p in (ROOT / "results" / "predictions").glob("*__bc5cdr__test.meta.json"):
        s = json.loads(p.read_text()).get("settings", {})
        if s.get("backend") == "ollama":
            names.add(s["model"])
    return sorted(names)


def ollama_files(model):
    """(source path, path inside ollama_models/) for one pulled model: its manifest and blobs."""
    name, _, tag = model.partition(":")
    manifest = OLLAMA_DIR / "manifests" / "registry.ollama.ai" / "library" / name / (tag or "latest")
    if not manifest.exists():
        raise SystemExit(f"{model} is not pulled in {OLLAMA_DIR}")
    data = json.loads(manifest.read_text())
    files = [(manifest, manifest.relative_to(OLLAMA_DIR))]
    for layer in data["layers"] + [data["config"]]:
        blob = OLLAMA_DIR / "blobs" / layer["digest"].replace(":", "-")
        files.append((blob, blob.relative_to(OLLAMA_DIR)))
    return files


def main(argv=None):
    """Parse options and write the submission zip."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--with-checkpoints", action="store_true", help="include checkpoints/ (encoder weights)")
    ap.add_argument("--with-ollama-models", action="store_true", help="include the local LLM weights")
    ap.add_argument("--models", nargs="*", help="Ollama models to include (default: those with test runs)")
    ap.add_argument("--out", default=str(ROOT / "dist" / f"{NAME}.zip"))
    args = ap.parse_args(argv)

    files = [(p, p.relative_to(ROOT)) for p in tracked_files() if p.is_file()]
    data = sorted((ROOT / "data" / "bc5cdr").glob("*.jsonl"))
    if not data:
        raise SystemExit("data/bc5cdr/*.jsonl missing: run `python -m src.data` first")
    data += sorted((ROOT / "data" / "ncbi").glob("*.jsonl")) + sorted((ROOT / "data" / "subsets").glob("*.jsonl"))
    files += [(p, p.relative_to(ROOT)) for p in data]
    if not REPORT.exists():
        raise SystemExit("report/Team115_FinalReport.pdf missing: run `python report/build_report.py` first")
    files.append((REPORT, Path(REPORT.name)))       # the report also sits at the top of the zip
    if args.with_checkpoints:
        ck = [p for p in (ROOT / "checkpoints").rglob("*") if p.is_file()] if (ROOT / "checkpoints").exists() else []
        if not ck:
            raise SystemExit("--with-checkpoints: no files under checkpoints/")
        files += [(p, p.relative_to(ROOT)) for p in ck]
    if args.with_ollama_models:
        for m in args.models or local_llm_models():
            files += [(src, Path("ollama_models") / rel) for src, rel in ollama_files(m)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p, _ in files)
    print(f"writing {len(files)} files ({total / 1e9:.2f} GB before compression) to {out}")
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:
        for src, rel in files:
            big = src.stat().st_size > 50e6 or src.suffix in STORE_SUFFIXES or "ollama_models" in rel.parts
            z.write(src, Path(NAME) / rel, compress_type=zipfile.ZIP_STORED if big else zipfile.ZIP_DEFLATED)
    print(f"done: {out} ({out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    sys.exit(main())
