"""Weak pairs are flagged, not removed, and the stretch maths is untouched."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pears

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class WeakNoteTest(unittest.TestCase):
    def test_near_zero_and_near_identical(self):
        self.assertEqual(pears.weak_note(-0.01), "weak pair — barely move together")
        self.assertEqual(pears.weak_note(0.08), "weak pair — barely move together")
        self.assertEqual(pears.weak_note(-0.06), "weak pair — barely move together")
        self.assertEqual(pears.weak_note(1.0), "weak pair — almost the same stock")
        self.assertEqual(pears.weak_note(0.98), "weak pair — almost the same stock")

    def test_ordinary_pairs_are_not_flagged(self):
        for corr in (0.14, 0.30, 0.46, 0.67, 0.90, 0.92, -0.20):
            self.assertIsNone(pears.weak_note(corr), corr)

    def test_list_note_is_kept_and_prefixed(self):
        self.assertEqual(pears.weak_note(0.9, "barely move together"), "weak pair — barely move together")
        self.assertEqual(pears.weak_note(0.2, "weak pair — already written"), "weak pair — already written")

    def test_published_correlations_match_the_examples(self):
        with open(os.path.join(HERE, "docs", "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        notes = {p["id"]: pears.weak_note(p["corr"]) for p in summary["pairs"]}
        self.assertEqual(notes["XOM-FSLR"], "weak pair — barely move together")
        self.assertEqual(notes["XLE-ICLN"], "weak pair — barely move together")
        self.assertEqual(notes["DAL-XOM"], "weak pair — barely move together")
        self.assertEqual(notes["GOOGL-GOOG"], "weak pair — almost the same stock")
        self.assertIsNone(notes["V-MA"])
        self.assertIsNone(notes["XOM-CVX"])
        self.assertIsNone(notes["DAL-UAL"])

    def test_pair_list_flags_them_and_deletes_nobody(self):
        with open(os.path.join(HERE, "pears_list.json"), encoding="utf-8") as f:
            plist = json.load(f)
        ids = [p["a"] + "-" + p["b"] for p in plist]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("XOM-CVX", ids)
        self.assertIn("V-MA", ids)
        flagged = {p["a"] + "-" + p["b"]: p.get("weak") for p in plist if p.get("weak")}
        self.assertEqual(flagged, {
            "GOOGL-GOOG": "almost the same stock",
            "XOM-FSLR": "barely move together",
            "XLE-ICLN": "barely move together",
            "DAL-XOM": "barely move together",
        })


if __name__ == "__main__":
    unittest.main()
