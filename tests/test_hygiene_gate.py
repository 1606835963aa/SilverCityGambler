"""Gate 3: Data schema, bilingual locale parity, and fixture privacy verification."""

from __future__ import annotations

import unittest
from pathlib import Path

from scarlet_gambit.data_loader import CardDatabase
from tools.check_hygiene import check_data_contracts, check_working_tree

REPO_ROOT = Path(__file__).resolve().parent.parent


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
        for subdir in ("scarlet_gambit", "data", "locales", "tools", "tests"):
            target = REPO_ROOT / subdir
            issues = check_working_tree(target, tracked_only=False)
            self.assertEqual(issues, [], f"Privacy issues in {subdir}: {issues}")


if __name__ == "__main__":
    unittest.main()
