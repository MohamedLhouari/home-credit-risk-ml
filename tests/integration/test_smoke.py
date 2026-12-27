"""Exercise the installed package and check the synthetic fixture contract."""

import csv
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from home_credit.config import load_settings

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "synthetic"


def read_fixture(path: Path) -> list[dict[str, str]]:
    """Read a tiny synthetic file into memory for test assertions only."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class SmokeTests(unittest.TestCase):
    def test_python_and_default_settings(self) -> None:
        self.assertEqual(sys.version_info[:2], (3, 11))
        settings = load_settings(ROOT / "configs" / "default.toml")
        self.assertEqual(settings.random_seed, 42)
        self.assertEqual(settings.raw_dir, ROOT / "data" / "raw")
        self.assertEqual(settings.artifacts_dir, ROOT / "artifacts")

    def test_synthetic_applications_in_isolated_workspace(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "configs" / "default.toml"
            config.parent.mkdir()
            shutil.copyfile(ROOT / "configs" / "default.toml", config)
            settings = load_settings(config)
            self.assertEqual(settings.raw_dir, root / "data" / "raw")
            shutil.copytree(FIXTURES, settings.raw_dir)
            train = read_fixture(settings.raw_dir / "application_train.csv")
            test = read_fixture(settings.raw_dir / "application_test.csv")

        self.assertTrue(train and test)
        self.assertEqual({row["TARGET"] for row in train}, {"0", "1"})
        self.assertNotIn("TARGET", test[0])
        self.assertEqual(set(train[0]) - {"TARGET"}, set(test[0]))
        ids = [row["SK_ID_CURR"] for row in train + test]
        self.assertTrue(all(ids))
        self.assertEqual(len(ids), len(set(ids)), "Duplicate or shared applicant ID")
