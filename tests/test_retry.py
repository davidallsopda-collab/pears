"""Retry a failed Yahoo download once, and keep the previous pair if it still fails."""

import json
import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pears


def yf_raw(closes):
    """A download result shaped like yfinance: raw['Close'] is one column per ticker."""
    if list(closes.columns) == ["Close"] or (len(closes.columns) == 1 and closes.columns[0] == "Close"):
        return closes
    cols = pd.MultiIndex.from_product([["Close"], list(closes.columns)])
    return pd.DataFrame(closes.values, index=closes.index, columns=cols)


class DownloadRetryTest(unittest.TestCase):
    def test_empty_ticker_is_retried_once_and_filled(self):
        idx = pd.date_range("2024-01-02", periods=4, freq="B", tz="UTC")
        sleeps = []
        calls = []

        def download(symbols, start):
            symbols = list(symbols)
            calls.append(symbols)
            if symbols == ["DIA", "MGK", "QQQ"]:
                frame = pd.DataFrame({
                    "DIA": [1.0, 2.0, 3.0, 4.0],
                    "MGK": [2.0, 2.0, 2.0, 2.0],
                    "QQQ": [float("nan")] * 4,
                }, index=idx)
                return yf_raw(frame)
            if symbols == ["QQQ"]:
                return yf_raw(pd.DataFrame({"Close": [10.0, 11.0, 12.0, 13.0]}, index=idx))
            raise AssertionError(symbols)

        close = pears.download_closes(
            ["QQQ", "MGK", "DIA"], "2024-01-01",
            download=download, sleep=lambda s: sleeps.append(s), pause=3,
        )
        self.assertEqual(sleeps, [3])
        self.assertEqual(calls, [["DIA", "MGK", "QQQ"], ["QQQ"]])
        self.assertEqual(list(close["QQQ"]), [10.0, 11.0, 12.0, 13.0])
        self.assertEqual(list(close["DIA"]), [1.0, 2.0, 3.0, 4.0])

    def test_whole_download_error_is_retried_once(self):
        idx = pd.date_range("2024-01-02", periods=2, freq="B", tz="UTC")
        sleeps = []
        calls = {"n": 0}

        def download(symbols, start):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("database is locked")
            symbols = list(symbols)
            frame = pd.DataFrame({s: [1.0, 2.0] for s in symbols}, index=idx)
            return yf_raw(frame)

        close = pears.download_closes(
            ["QQQ", "MGK"], "2024-01-01",
            download=download, sleep=lambda s: sleeps.append(s), pause=3,
        )
        self.assertEqual(sleeps, [3])
        self.assertEqual(calls["n"], 2)
        self.assertFalse(pears._missing_symbols(close, ["MGK", "QQQ"]))

    def test_still_empty_after_retry_stays_empty(self):
        idx = pd.date_range("2024-01-02", periods=2, freq="B", tz="UTC")
        sleeps = []

        def download(symbols, start):
            symbols = list(symbols)
            frame = pd.DataFrame({s: [float("nan"), float("nan")] for s in symbols}, index=idx)
            return yf_raw(frame)

        close = pears.download_closes(
            ["QQQ"], "2024-01-01",
            download=download, sleep=lambda s: sleeps.append(s), pause=3,
        )
        self.assertEqual(sleeps, [3])
        self.assertEqual(pears._missing_symbols(close, ["QQQ"]), ["QQQ"])


class KeepPreviousTest(unittest.TestCase):
    def _detail(self):
        return {
            "id": "MGK-QQQ", "a": "MGK", "b": "QQQ",
            "names": {"MGK": "Mega-cap growth", "QQQ": "Nasdaq 100"},
            "group": "Big tech funds", "kind": "twins", "days": 3,
            "last_date": "2026-11-28", "z": 0.2,
            "signal": {"code": "normal", "text": "Normal"},
            "stats": {"corr": 0.9, "corr30": 0.95}, "half_life": 5.0,
            "rotation": {
                "best_band": 1.5, "now_holding": "QQQ", "test_return": 1.0,
                "hold_a": 1.0, "hold_b": 2.0, "hold_mix": 1.5,
                "tone": "flip", "verdict": "No better than just holding both",
                "test_trades": 4, "test_wins": 2,
            },
            "today": {"a_move": 0.1, "b_move": 0.2, "gap": 0.0, "tag": "inline"},
            "history": {
                "dates": ["2026-11-26", "2026-11-27", "2026-11-28"],
                "ratio": [1.0, 1.1, 1.2], "z": [0.0, 0.1, 0.2],
                "MGK": [10.0, 10.0, 10.0], "QQQ": [9.0, 9.0, 9.0],
            },
        }

    def test_failed_pair_keeps_previous_row_and_marks_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            detail = self._detail()
            with open(os.path.join(tmp, "data", "MGK-QQQ.json"), "w", encoding="utf-8") as f:
                json.dump(detail, f)
            prev = {"MGK-QQQ": {
                "id": "MGK-QQQ", "a": "MGK", "b": "QQQ", "last_date": "2026-11-28",
                "names": detail["names"], "group": "Big tech funds", "kind": "twins",
                "tone": "flip", "verdict": "No better than just holding both", "spark": [1, 2],
            }}
            row = pears.keep_previous("MGK-QQQ", prev, "2026-12-01T03:28:48+00:00", tmp)
            self.assertTrue(row["stale"])
            self.assertEqual(row["stale_since"], "2026-12-01T03:28:48+00:00")
            self.assertEqual(row["spark"], [1, 2])  # previous entry, not a recomputed one
            with open(os.path.join(tmp, "data", "MGK-QQQ.json"), encoding="utf-8") as f:
                saved = json.load(f)
            self.assertTrue(saved["stale"])
            self.assertEqual(saved["stale_since"], "2026-12-01T03:28:48+00:00")
            self.assertEqual(saved["last_date"], "2026-11-28")

    def test_stale_since_is_kept_when_it_fails_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            detail = self._detail()
            detail["stale"] = True
            detail["stale_since"] = "2026-12-01T03:28:48+00:00"
            with open(os.path.join(tmp, "data", "MGK-QQQ.json"), "w", encoding="utf-8") as f:
                json.dump(detail, f)
            prev = {"MGK-QQQ": {"id": "MGK-QQQ", "stale": True, "stale_since": "2026-12-01T03:28:48+00:00", "spark": [1]}}
            row = pears.keep_previous("MGK-QQQ", prev, "2026-12-01T04:00:00+00:00", tmp)
            self.assertEqual(row["stale_since"], "2026-12-01T03:28:48+00:00")

    def test_detail_file_restores_a_pair_already_missing_from_the_list(self):
        """The 1 Dec run deleted MGK-QQQ from summary.json but left the data file."""
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            with open(os.path.join(tmp, "data", "MGK-QQQ.json"), "w", encoding="utf-8") as f:
                json.dump(self._detail(), f)
            row = pears.keep_previous("MGK-QQQ", {}, "2026-12-01T03:28:48+00:00", tmp)
            self.assertEqual(row["id"], "MGK-QQQ")
            self.assertEqual(row["last_date"], "2026-11-28")
            self.assertTrue(row["stale"])
            self.assertEqual(row["names"]["QQQ"], "Nasdaq 100")

    def test_nothing_to_keep_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(pears.keep_previous("NO-SUCH", {}, "2026-12-01T00:00:00+00:00", tmp))

    def test_empty_ticker_does_not_drop_the_pair(self):
        """QQQ all-NaN is the 'database is locked' result: the pair stays on the list."""
        import numpy as np
        idx = pd.bdate_range("2024-01-02", periods=80)
        rng = np.random.default_rng(1)
        visa = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(idx)))
        mastercard = 80 * np.cumprod(1 + rng.normal(0.0003, 0.01, len(idx)))
        close = pd.DataFrame({
            "V": visa, "MA": mastercard,
            "MGK": visa, "QQQ": [float("nan")] * len(idx),
        }, index=idx)
        plist = [
            {"a": "V", "b": "MA", "na": "Visa", "nb": "Mastercard", "group": "Payments", "kind": "twins"},
            {"a": "MGK", "b": "QQQ", "na": "Mega-cap growth", "nb": "Nasdaq 100", "group": "Big tech funds", "kind": "twins"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            with open(os.path.join(tmp, "data", "MGK-QQQ.json"), "w", encoding="utf-8") as f:
                json.dump(self._detail(), f)
            prev = {"MGK-QQQ": {
                "id": "MGK-QQQ", "a": "MGK", "b": "QQQ", "last_date": "2026-11-28",
                "names": {"MGK": "Mega-cap growth", "QQQ": "Nasdaq 100"},
                "group": "Big tech funds", "kind": "twins", "spark": [1.1, 1.2],
                "tone": "flip", "verdict": "kept",
            }}
            with self.assertRaises(Exception):
                pears.build(close, plist[1])
            rows = pears.collect_rows(plist, close, prev, "2026-12-01T03:28:48+00:00", tmp, {})
            ids = [r["id"] for r in rows]
            self.assertEqual(ids, ["V-MA", "MGK-QQQ"])
            kept = rows[1]
            self.assertTrue(kept["stale"])
            self.assertEqual(kept["stale_since"], "2026-12-01T03:28:48+00:00")
            self.assertEqual(kept["spark"], [1.1, 1.2])
            with open(os.path.join(tmp, "data", "V-MA.json"), encoding="utf-8") as f:
                fresh = json.load(f)
            self.assertNotIn("stale", fresh)
            with open(os.path.join(tmp, "data", "MGK-QQQ.json"), encoding="utf-8") as f:
                saved = json.load(f)
            self.assertTrue(saved["stale"])
            self.assertEqual(saved["z"], 0.2)  # previous maths, not a rewrite


if __name__ == "__main__":
    unittest.main()
