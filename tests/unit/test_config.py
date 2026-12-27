"""Test configuration parsing in disposable directories."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from home_credit.config import load_settings


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.config = self.root / "settings.toml"

    def write_config(
        self, *, seed: str = "42", data: str = "data", output: str = "out"
    ) -> None:
        """Write a small config, leaving seed as a TOML literal for negative tests."""
        self.config.write_text(
            f"random_seed = {seed}\ndata_dir = '{data}'\nartifacts_dir = '{output}'\n",
            encoding="utf-8",
        )

    def test_paths_are_relative_to_config_and_loading_has_no_side_effects(self) -> None:
        self.write_config()
        settings = load_settings(self.config)
        self.assertEqual(settings.raw_dir, self.root / "data" / "raw")
        self.assertEqual(settings.artifacts_dir, self.root / "out")
        self.assertFalse(settings.data_dir.exists())
        self.assertFalse(settings.artifacts_dir.exists())

    def test_invalid_seeds_are_rejected(self) -> None:
        for seed in ("true", "-1", "4294967296", "'42'", "1.5"):
            with self.subTest(seed=seed):
                self.write_config(seed=seed)
                with self.assertRaisesRegex(ValueError, "random_seed"):
                    load_settings(self.config)

    def test_empty_directory_is_rejected(self) -> None:
        self.write_config(data="  ")
        with self.assertRaisesRegex(ValueError, "data_dir"):
            load_settings(self.config)

    def test_duckdb_limits_are_positive_integers(self) -> None:
        for option in (
            "threads = true",
            "threads = 0",
            "memory_mb = -1",
            "memory_mb = 1.5",
        ):
            with self.subTest(option=option):
                self.write_config()
                with self.config.open("a", encoding="utf-8") as file:
                    file.write(f"[duckdb]\n{option}\n")
                with self.assertRaisesRegex(ValueError, "duckdb"):
                    load_settings(self.config)

    def test_data_and_artifact_trees_must_be_disjoint(self) -> None:
        for output in ("data", "data/raw", "other/../data", "."):
            with self.subTest(output=output):
                self.write_config(output=output)
                with self.assertRaisesRegex(ValueError, "separate"):
                    load_settings(self.config)
