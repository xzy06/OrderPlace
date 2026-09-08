"""Portable filesystem configuration for the OrderPlace scripts.

Environment variables are inherited by evaluation workers. Relative paths supplied
by a caller are resolved before any external loader changes the working directory.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve(variable, default):
    return Path(os.environ.get(variable) or default).expanduser().resolve()


def data_root():
    return _resolve("ORDERPLACE_DATA_ROOT", PROJECT_ROOT / "data")


def eaplace_root():
    return _resolve("ORDERPLACE_EAPLACE_ROOT", PROJECT_ROOT / "external" / "EAPlace-master")


def layout_cache_path(dataset, n_samples, base_seed):
    directory = _resolve("ORDERPLACE_CACHE_DIR", PROJECT_ROOT / ".cache" / "orderplace")
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory / f"initial_layouts_{dataset}_n{n_samples}_seed{base_seed}.pkl")


def add_path_arguments(parser):
    group = parser.add_argument_group("filesystem configuration")
    group.add_argument("--data_root", help="Benchmark root (or ORDERPLACE_DATA_ROOT; default: ./data beside the scripts)")
    group.add_argument("--eaplace_root", help="External EAPlace checkout (or ORDERPLACE_EAPLACE_ROOT)")
    group.add_argument("--cache_dir", help="Initial-layout cache directory (or ORDERPLACE_CACHE_DIR)")


def configure_paths(args):
    for argument, variable in (
        ("data_root", "ORDERPLACE_DATA_ROOT"),
        ("eaplace_root", "ORDERPLACE_EAPLACE_ROOT"),
        ("cache_dir", "ORDERPLACE_CACHE_DIR"),
    ):
        value = getattr(args, argument, None) or os.environ.get(variable)
        if value:
            os.environ[variable] = str(Path(value).expanduser().resolve())
