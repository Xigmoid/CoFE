"""Unit tests for the YAML config system (no torch required).

Run with:  python -m pytest tests/ -q   (or python -m unittest discover tests)
"""

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cofe.config import (  # noqa: E402
    _coerce_override,
    _lookup,
    add_config_args,
    interpolate,
    load_paths,
    load_stage_config,
    parse_with_config,
)


class TestInterpolation(unittest.TestCase):
    def test_whole_string_reference_keeps_type(self):
        table = {"paths": {"a": {"n": 42}}}
        self.assertEqual(interpolate("${paths.a.n}", table), 42)

    def test_embedded_reference(self):
        table = {"paths": {"root": "runs", "sub": "${paths.root}/x"}}
        self.assertEqual(interpolate("${paths.sub}/y", table), "runs/x/y")

    def test_missing_reference_raises(self):
        with self.assertRaises(KeyError):
            interpolate("${paths.nope}", {"paths": {}})

    def test_nested_structures(self):
        table = {"paths": {"o": "out"}}
        obj = {"a": ["${paths.o}/1", {"b": "${paths.o}/2"}], "c": 1}
        self.assertEqual(
            interpolate(obj, table),
            {"a": ["out/1", {"b": "out/2"}], "c": 1},
        )


class TestPathsFile(unittest.TestCase):
    def test_repo_paths_yaml_loads_and_resolves(self):
        paths = load_paths()
        manifest = paths["paths"]["data"]["manifest"]
        # derived entry must resolve through the internal reference
        self.assertTrue(manifest.startswith(paths["paths"]["data"]["manifest_dir"]))
        self.assertIn("manifest.jsonl", manifest)


class TestParseWithConfig(unittest.TestCase):
    def _parser(self):
        p = argparse.ArgumentParser()
        p.add_argument("--model_path", default=None)
        p.add_argument("--lr", type=float, default=1e-3)
        p.add_argument("--epochs", type=int, default=1)
        p.add_argument("--verbose", action="store_true")
        add_config_args(p)
        return p

    def test_yaml_defaults_then_cli_override(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "stage.yaml"
            cfg.write_text(
                "model_path: ${paths.models.student}\n"
                "lr: 5.0e-6\n"
                "epochs: 3\n",
                encoding="utf-8",
            )
            args = parse_with_config(
                self._parser(),
                ["--config", str(cfg)],
                default_config=None,
            )
            self.assertEqual(args.model_path, load_paths()["paths"]["models"]["student"])
            self.assertEqual(args.lr, 5.0e-6)
            self.assertEqual(args.epochs, 3)

            # CLI flag wins over YAML
            args2 = parse_with_config(
                self._parser(),
                ["--config", str(cfg), "--epochs", "7"],
            )
            self.assertEqual(args2.epochs, 7)

    def test_set_override(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "stage.yaml"
            cfg.write_text("lr: 1.0e-4\n", encoding="utf-8")
            args = parse_with_config(
                self._parser(),
                ["--config", str(cfg), "--set", "lr=0.5", "--set", "epochs=2"],
            )
            self.assertEqual(args.lr, 0.5)
            self.assertEqual(args.epochs, 2)

    def test_unknown_yaml_keys_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "stage.yaml"
            cfg.write_text("some_other_entry_point_key: 1\nlr: 2.0e-5\n", encoding="utf-8")
            args = parse_with_config(self._parser(), ["--config", str(cfg)])
            self.assertEqual(args.lr, 2.0e-5)

    def test_coerce_override(self):
        self.assertEqual(_coerce_override("3"), 3)
        self.assertEqual(_coerce_override("0.25"), 0.25)
        self.assertIs(_coerce_override("true"), True)
        self.assertIsNone(_coerce_override("null"))


class TestLookup(unittest.TestCase):
    def test_dotted_lookup(self):
        table = {"a": {"b": {"c": 5}}}
        self.assertEqual(_lookup(table, "a.b.c"), 5)

    def test_missing_key(self):
        with self.assertRaises(KeyError):
            _lookup({"a": 1}, "a.b.c")


if __name__ == "__main__":
    unittest.main()
