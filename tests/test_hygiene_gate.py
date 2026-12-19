"""Gate 3: Data schema, bilingual locale parity, card_icons sync, and privacy verification."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scarlet_gambit.data_loader import CardDatabase
from tools.check_hygiene import check_data_contracts, check_working_tree

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_minimal_synced_repo(root: Path) -> None:
    """Create a minimal valid repo layout with 2 synced cards & card_icons artifacts."""
    (root / "data" / "card_icons").mkdir(parents=True, exist_ok=True)
    (root / "data" / "templates").mkdir(parents=True, exist_ok=True)
    (root / "locales").mkdir(parents=True, exist_ok=True)

    cards_payload = {
        "schema_version": 2,
        "cards": [
            {
                "id": "inf_alpha",
                "category": "informant",
                "rarity": "common",
                "name": {"en": "Alpha", "zh": "阿尔法"},
                "confirmed": {"en": True, "zh": True},
            },
            {
                "id": "seal_beta",
                "category": "seal",
                "rarity": "rare",
                "name": {"en": "Beta", "zh": "贝塔"},
                "confirmed": {"en": True, "zh": True},
            },
        ],
    }
    (root / "data" / "cards.json").write_text(
        json.dumps(cards_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (root / "locales" / "zh_CN.json").write_text(json.dumps({"a": "甲"}), encoding="utf-8")
    (root / "locales" / "en_US.json").write_text(json.dumps({"a": "A"}), encoding="utf-8")

    # Minimal valid PNG header bytes (non-empty)
    png_stub = b"\x89PNG\r\n\x1a\n"
    (root / "data" / "card_icons" / "inf_alpha.png").write_bytes(png_stub)
    (root / "data" / "card_icons" / "seal_beta.png").write_bytes(png_stub)

    index_payload = [
        {"id": "inf_alpha", "category": "informant", "icon": "data/card_icons/inf_alpha.png"},
        {"id": "seal_beta", "category": "seal", "icon": "data/card_icons/seal_beta.png"},
    ]
    (root / "data" / "templates" / "card_icons_index.json").write_text(
        json.dumps(index_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(
        root / "data" / "templates" / "card_icons.npz",
        features=np.zeros((2, 8, 6, 3), dtype=np.float32),
        card_ids=np.array(["inf_alpha", "seal_beta"]),
        categories=np.array(["informant", "seal"]),
    )


class TestHygieneGate(unittest.TestCase):
    def test_v2_cards_and_locales_contracts(self) -> None:
        issues = check_data_contracts(REPO_ROOT)
        self.assertEqual(issues, [], f"Data contract issues: {issues}")

        db = CardDatabase.load()
        # All 9 Lagers must exist and cover all 9 hand types
        lager_hands = {c.upgrade_hand_type for c in db.by_category("lager")}
        self.assertEqual(len(lager_hands), 9)
        self.assertNotIn(None, lager_hands)

    def test_redacted_fixtures_and_new_code_have_zero_privacy_leaks(self) -> None:
        tracked_issues = check_working_tree(REPO_ROOT, tracked_only=True)
        self.assertEqual(tracked_issues, [], f"Tracked repo privacy/binary issues: {tracked_issues}")

        for subdir in ("scarlet_gambit", "data", "locales", "tools", "tests", "docs"):
            target = REPO_ROOT / subdir
            if not target.exists():
                continue
            issues = check_working_tree(target, tracked_only=False)
            self.assertEqual(issues, [], f"Privacy issues in {subdir}: {issues}")

    def test_tracked_working_tree_scans_root_docs_and_docs_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
            # Build synthetic trigger strings dynamically so this test file itself stays hygiene-clean.
            fake_home = "C:" + "\\Users\\" + "realalice\\secret"
            fake_uid = "100" + "9876543"
            (root / "AGENTS.md").write_text(f"See {fake_home}\n", encoding="utf-8")
            (root / "docs").mkdir()
            (root / "docs" / "GUIDE.md").write_text(f"Sample UID: {fake_uid}\n", encoding="utf-8")
            subprocess.run(["git", "add", "AGENTS.md", "docs/GUIDE.md"], cwd=str(root), check=True)

            issues = check_working_tree(root, tracked_only=True)
            joined = "\n".join(issues)
            self.assertIn("AGENTS.md", joined)
            self.assertIn("docs/GUIDE.md", joined)

    def test_check_hygiene_top_level_imports_remain_stdlib_only(self) -> None:
        src = (REPO_ROOT / "tools" / "check_hygiene.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertNotIn("numpy", top_imports)

    def test_card_icons_contract_passes_when_synced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            self.assertEqual(check_data_contracts(root), [])

    def test_card_icons_contract_catches_missing_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            (root / "data" / "card_icons" / "seal_beta.png").unlink()
            issues = check_data_contracts(root)
            self.assertTrue(issues, "Expected missing PNG to be reported")
            self.assertTrue(any("seal_beta" in msg for msg in issues), issues)

    def test_card_icons_contract_catches_extra_unindexed_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            (root / "data" / "card_icons" / "inf_unindexed.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            issues = check_data_contracts(root)
            self.assertTrue(issues, "Expected unindexed PNG to be reported")
            self.assertTrue(any("inf_unindexed" in msg for msg in issues), issues)

    def test_card_icons_contract_catches_index_vs_npz_order_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            np.savez_compressed(
                root / "data" / "templates" / "card_icons.npz",
                features=np.zeros((2, 8, 6, 3), dtype=np.float32),
                card_ids=np.array(["seal_beta", "inf_alpha"]),
                categories=np.array(["seal", "informant"]),
            )
            issues = check_data_contracts(root)
            self.assertTrue(issues, "Expected index vs npz order mismatch to be reported")
            self.assertTrue(any("order" in msg.lower() or "card_icons" in msg.lower() for msg in issues), issues)

    def test_card_icons_contract_catches_index_vs_npz_id_and_category_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            np.savez_compressed(
                root / "data" / "templates" / "card_icons.npz",
                features=np.zeros((2, 8, 6, 3), dtype=np.float32),
                card_ids=np.array(["inf_alpha", "seal_beta"]),
                categories=np.array(["informant", "lager"]),
            )
            issues = check_data_contracts(root)
            self.assertTrue(issues, "Expected category mismatch between index and npz to be reported")
            self.assertTrue(any("categor" in msg.lower() for msg in issues), issues)

    def test_card_icons_contract_catches_features_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            np.savez_compressed(
                root / "data" / "templates" / "card_icons.npz",
                features=np.zeros((1, 8, 6, 3), dtype=np.float32),
                card_ids=np.array(["inf_alpha", "seal_beta"]),
                categories=np.array(["informant", "seal"]),
            )
            issues = check_data_contracts(root)
            self.assertTrue(issues, "Expected features.shape[0] != len(card_ids) to be reported")
            self.assertTrue(any("features" in msg.lower() or "shape" in msg.lower() for msg in issues), issues)

    def test_card_icons_contract_catches_unknown_card_id_or_category_mismatch_with_cards_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            # Replace seal_beta with unknown card ID everywhere in icons/index/npz
            (root / "data" / "card_icons" / "seal_beta.png").unlink()
            (root / "data" / "card_icons" / "seal_ghost.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            index_payload = [
                {"id": "inf_alpha", "category": "lager", "icon": "data/card_icons/inf_alpha.png"},
                {"id": "seal_ghost", "category": "seal", "icon": "data/card_icons/seal_ghost.png"},
            ]
            (root / "data" / "templates" / "card_icons_index.json").write_text(
                json.dumps(index_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            np.savez_compressed(
                root / "data" / "templates" / "card_icons.npz",
                features=np.zeros((2, 8, 6, 3), dtype=np.float32),
                card_ids=np.array(["inf_alpha", "seal_ghost"]),
                categories=np.array(["lager", "seal"]),
            )
            issues = check_data_contracts(root)
            joined = "\n".join(issues)
            self.assertIn("seal_ghost", joined)
            self.assertIn("inf_alpha", joined)

    def test_card_icons_contract_catches_missing_numpy_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            with mock.patch.dict(sys.modules, {"numpy": None}):
                issues = check_data_contracts(root)
            self.assertTrue(issues, "Expected missing numpy to emit a [SCHEMA] issue")
            self.assertTrue(any("numpy" in msg.lower() and "[SCHEMA]" in msg for msg in issues), issues)

    def test_data_contracts_catches_non_dict_cards_corrupt_index_duplicate_id_and_dir_png(self) -> None:
        # 1. Valid non-dict JSON in data/cards.json (e.g. []) must be rejected
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data").mkdir(parents=True)
            (root / "data" / "cards.json").write_text("[]\n", encoding="utf-8")
            issues = check_data_contracts(root)
            self.assertTrue(
                any("data/cards.json must be a JSON object" in msg for msg in issues),
                f"Expected non-dict cards.json issue, got: {issues}",
            )

        # 2. Corrupt card_icons_index.json must emit a [SCHEMA] issue
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            (root / "data" / "templates" / "card_icons_index.json").write_text("{broken", encoding="utf-8")
            issues = check_data_contracts(root)
            self.assertTrue(any("Invalid JSON" in msg and "card_icons_index.json" in msg for msg in issues), issues)

        # 3. Duplicate ID in card_icons_index.json must emit a [SCHEMA] issue
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            dup_index = [
                {"id": "inf_alpha", "category": "informant", "icon": "data/card_icons/inf_alpha.png"},
                {"id": "inf_alpha", "category": "informant", "icon": "data/card_icons/inf_alpha.png"},
                {"id": "seal_beta", "category": "seal", "icon": "data/card_icons/seal_beta.png"},
            ]
            (root / "data" / "templates" / "card_icons_index.json").write_text(
                json.dumps(dup_index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            issues = check_data_contracts(root)
            self.assertTrue(any("duplicate id" in msg and "inf_alpha" in msg for msg in issues), issues)

        # 4. A directory named *.png inside data/card_icons/ is not a PNG file and must be ignored
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_synced_repo(root)
            (root / "data" / "card_icons" / "not_a_file.png").mkdir()
            self.assertEqual(check_data_contracts(root), [])


if __name__ == "__main__":
    unittest.main()
