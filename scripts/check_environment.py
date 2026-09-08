#!/usr/bin/env python
"""Check local dependencies and benchmark paths without loading data or calling APIs."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import add_path_arguments, configure_paths, data_root, eaplace_root
from common import grid_setting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(grid_setting))
    parser.add_argument("--provider", choices=["mock", "openai", "anthropic", "chatanywhere", "ollama"])
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    failed = False
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("MISSING: Python 3.10 or newer")
        failed = True
    modules = ["numpy", "scipy", "cv2", "matplotlib"]
    provider_modules = {"openai": "openai", "chatanywhere": "openai", "anthropic": "anthropic", "ollama": "requests"}
    if args.provider in provider_modules:
        modules.append(provider_modules[args.provider])
    for module in modules:
        present = importlib.util.find_spec(module) is not None
        print(f"{'OK' if present else 'MISSING'}: {module}")
        failed |= not present
    credentials = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "chatanywhere": "ChatAnywhere_API_KEY"}
    if args.provider in credentials:
        variable = credentials[args.provider]
        present = bool(os.environ.get(variable))
        print(f"{'OK' if present else 'MISSING'}: {variable} (value not displayed)")
        failed |= not present
    print(f"Benchmark root: {data_root()}")
    required = []
    if args.dataset in {"bigblue2", "bigblue4"}:
        external = eaplace_root()
        required = [external / "placedb.py", external / "node_list" / f"node_list_{args.dataset}_1024.pkl"]
        print("EAPlace's own benchmark paths must also be configured; see docs/DATASETS.md.")
    elif args.dataset == "ariane":
        required = [data_root() / "ariane" / "netlist.pb.txt", data_root() / "ariane" / "read_info.py"]
        helpers = [data_root() / "place_db_proto.py", data_root() / "ariane" / "place_db_proto.py"]
        if not any(path.is_file() for path in helpers):
            print("MISSING: place_db_proto.py in benchmark root or ariane directory")
            failed = True
    elif args.dataset:
        directory = data_root() / args.dataset
        required = [directory / f"{args.dataset}{suffix}" for suffix in ("_512.nodes", ".nets", ".pl")]
    for path in required:
        present = path.is_file()
        print(f"{'OK' if present else 'MISSING'}: {path}")
        failed |= not present
    if failed:
        print("Install requirements and/or configure paths. See README.md and docs/DATASETS.md.")
        return 1
    print("Local checks passed. No benchmark evaluation or provider connection was attempted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
