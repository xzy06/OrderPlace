"""Integration checks for public resource paths and executable strategy examples."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paths import add_path_arguments, configure_paths, data_root, layout_cache_path
from place_db import PlaceDB
from order_generator import create_custom_generator, create_context_from_placedb
from utils import _compute_macro_features


class PublicEntrypointTests(unittest.TestCase):
    def test_relative_path_options_are_normalized_for_workers(self):
        parser = argparse.ArgumentParser()
        add_path_arguments(parser)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=False):
            args = parser.parse_args(["--data_root", "examples/toy_data", "--cache_dir", directory])
            configure_paths(args)
            self.assertTrue(Path(os.environ["ORDERPLACE_DATA_ROOT"]).is_absolute())
            self.assertEqual(data_root(), Path("examples/toy_data").resolve())
            cache = Path(layout_cache_path("adaptec1", 2, 42))
            self.assertEqual(cache.parent, Path(directory).resolve())
            self.assertEqual(cache.name, "initial_layouts_adaptec1_n2_seed42.pkl")

    def test_bookshelf_fixture_and_custom_snippet(self):
        with patch.dict(os.environ, {"ORDERPLACE_DATA_ROOT": str(ROOT / "examples" / "toy_data")}):
            db = PlaceDB("adaptec1")
            self.assertEqual(set(db.node_info), {"o1", "o2", "o3", "o4"})
            self.assertEqual(db.net_cnt, 3)
            _compute_macro_features(db)
            context = create_context_from_placedb(db, 160, 72)
            code = (ROOT / "examples" / "connected_first.py").read_text()
            generator = create_custom_generator("connected_first_example", "example", code)
            self.assertIn(generator.select_next(context), context.remaining_macros)

    def test_help_runs_outside_repository_without_benchmark_data(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as directory:
            for script in ["run_evolution.py", "EA_unified.py", "evaluate_unified.py", "run_strategy_from_population.py"]:
                with self.subTest(script=script):
                    result = subprocess.run([sys.executable, "-B", str(ROOT / script), "--help"],
                                            cwd=directory, env=env, text=True, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--data_root", result.stdout)

    def test_missing_dataset_error_explains_configuration(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ORDERPLACE_DATA_ROOT": directory}):
            with self.assertRaisesRegex(FileNotFoundError, "ORDERPLACE_DATA_ROOT"):
                PlaceDB("adaptec1")


if __name__ == "__main__":
    unittest.main()
