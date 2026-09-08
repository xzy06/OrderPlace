#!/usr/bin/env python
"""Build a source-only ZIP using an explicit allowlist of release files."""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {
    "README.md", "README.zh-CN.md", "LICENSE", "THIRD_PARTY_NOTICES.md",
    "CITATION.cff", "requirements.txt", "requirements-llm.txt",
    ".gitignore", ".gitattributes", ".env.example",
}
SOURCE_FILES = {
    "EA_unified.py", "common.py", "evaluate_unified.py", "evolutionary_search.py",
    "greedy_placer_unified.py", "llm_adapters.py", "llm_search.py",
    "order_generator.py", "paths.py", "place_db.py", "run_evolution.py",
    "run_strategy_from_population.py", "utils.py", "visualize_evolution.py",
}
DIRECTORIES = {"docs", "examples", "scripts", "tests", ".github"}
SUFFIXES = {".md", ".py", ".json", ".yaml", ".yml", ".nodes", ".nets", ".pl"}


def release_files():
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or path.is_symlink():
            continue
        if any(part in {".git", "__pycache__", ".cache", ".venv"} for part in relative.parts):
            continue
        if len(relative.parts) == 1:
            if path.name in ROOT_FILES | SOURCE_FILES:
                yield path
        elif relative.parts[0] in DIRECTORIES and path.suffix in SUFFIXES:
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "OrderPlace-public.zip")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new --output path.")
    files = list(release_files())
    if not files:
        parser.error("No source files found.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            info = zipfile.ZipInfo((Path("OrderPlace") / path.relative_to(ROOT)).as_posix())
            info.date_time = (2026, 1, 1, 0, 0, 0)
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{digest}  {output.name}\n")
    print(f"Created {output.name}: {len(files)} files, {output.stat().st_size:,} bytes")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
