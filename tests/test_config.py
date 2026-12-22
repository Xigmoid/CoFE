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
    _resolve,
    add_config_args,
    get_section,
    load_config,
    parse_with_config,
)


class TestInterpolation(unittest.TestCase):
    def test_whole_string_reference_keeps_type(self):
        table = {"paths": {"n": 42}}
        self.assertEqual(_resolve("${paths.n}", table), 42)

    def test_embedded_reference(self):
        table = {"paths": {"root": "runs", "sub": "${paths.root}/x"}}
        self.assertEqual(_resolve("${paths.sub}/y", table), "runs/x/y")

    def test_chained_references(self):
        table = {
            "paths": {"root": "runs", "mid": "${paths.root}/a"},
            "warmup": {"out": "${paths.mid}/b"},
        }
        self.assertEqual(_resolve(table["warmup"]["out"], table), "runs/a/b")

    def test_missing_reference_raises(self):
        with self.assertRaises(KeyError):
            _resolve("${paths.nope}", {"paths": {}})

    def test_nested_structures(self):
        table = {"paths": {"o": "out"}}
        obj = {"a": ["${paths.o}/1", {"b": "${paths.o}/2"}], "c": 1}
        self.assertEqual(
            _resolve(obj, table),
            {"a": ["out/1", {"b": "out/2"}], "c": 1},
        )


class TestRepoConfig(unittest.TestCase):
    def test_repo_config_loads_and_resolves(self):
        cfg = load_config()
        manifest = cfg["paths"]["manifest"]
        # derived entry must resolve through the internal reference
        self.assertTrue(manifest.startswith(cfg["paths"]["manifest_dir"]))
        self.assertIn("manifest.jsonl", manifest)

    def test_sections_present_for_every_entry_point(self):
        cfg = load_config()
        for section in ("paths", "teacher", "prepare", "warmup",
                        "finetune", "distill", "teacher_logprobs",
                        "inference"):
            self.assertIn(section, cfg, f"missing section: {section}")

    def test_get_section(self):
        warm = get_section(None, "warmup")
        self.assertEqual(warm["model_path"], load_config()["paths"]["student_model"])
        with self.assertRaises(FileNotFoundError):
            get_section("/nonexistent.yaml", "warmup")


class TestParseWithConfig(unittest.TestCase):
    def _parser(self):
        p = argparse.ArgumentParser()
        p.add_argument("--model_path", default=None)
        p.add_argument("--lr", type=float, default=1e-3)
        p.add_argument("--epochs", type=int, default=1)
        p.add_argument("--verbose", action="store_true")
        add_config_args(p)
        return p

    def _write_cfg(self, td) -> Path:
        cfg = Path(td) / "config.yaml"
        cfg.write_text(
            "paths:\n"
            "  student_model: /tmp/fake_model\n"
            "warmup:\n"
            "  model_path: ${paths.student_model}\n"
            "  lr: 5.0e-6\n"
            "  epochs: 3\n",
            encoding="utf-8",
        )
        return cfg

    def test_section_defaults_then_cli_override(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._write_cfg(td)
            args = parse_with_config(
                self._parser(), ["--config", str(cfg)],
                default_config=None, section="warmup",
            )
            self.assertEqual(args.model_path, "/tmp/fake_model")
            self.assertEqual(args.lr, 5.0e-6)
            self.assertEqual(args.epochs, 3)

            # CLI flag wins over YAML
            args2 = parse_with_config(
                self._parser(),
                ["--config", str(cfg), "--epochs", "7"],
                section="warmup",
            )
            self.assertEqual(args2.epochs, 7)

    def test_other_sections_not_applied(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._write_cfg(td)
            # section=finetune has no model_path/lr keys -> defaults stay
            args = parse_with_config(
                self._parser(), ["--config", str(cfg)],
                default_config=None, section="finetune",
            )
            self.assertIsNone(args.model_path)
            self.assertEqual(args.lr, 1e-3)  # argparse default

    def test_set_override(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._write_cfg(td)
            args = parse_with_config(
                self._parser(),
                ["--config", str(cfg), "--set", "lr=0.5", "--set", "epochs=2"],
                section="warmup",
            )
            self.assertEqual(args.lr, 0.5)
            self.assertEqual(args.epochs, 2)

    def test_unknown_yaml_keys_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.yaml"
            cfg.write_text(
                "finetune:\n"
                "  some_other_entry_point_key: 1\n"
                "warmup:\n"
                "  lr: 2.0e-5\n",
                encoding="utf-8",
            )
            args = parse_with_config(
                self._parser(), ["--config", str(cfg)], section="warmup",
            )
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
