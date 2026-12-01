"""Full-day NYSE holidays are skipped. Early closes are not. The job exits 0."""

import os
import sys
import unittest
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pears

# Full-day closures from the NYSE calendar for 2026, 2027 and 2028.
# Early closes are listed separately and must NOT be treated as holidays.
FULL = {
    2026: [
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
        date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
        date(2026, 11, 26), date(2026, 12, 25),
    ],
    2027: [
        date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
        date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
        date(2027, 11, 25), date(2027, 12, 24),
    ],
    2028: [
        date(2028, 1, 17), date(2028, 2, 21), date(2028, 4, 14), date(2028, 5, 29),
        date(2028, 6, 19), date(2028, 7, 4), date(2028, 9, 4), date(2028, 11, 23),
        date(2028, 12, 25),
    ],
}
EARLY = [
    date(2026, 11, 27),  # day after Thanksgiving
    date(2026, 12, 24),  # Christmas Eve
    date(2027, 11, 26),
    date(2027, 12, 31),  # New Year's 2028 is a Saturday and is not observed
    date(2028, 7, 3),
    date(2028, 11, 24),
    date(2026, 12, 1),   # an ordinary Tuesday, including the day this was written
]


class HolidayTest(unittest.TestCase):
    def test_full_day_closures_match_the_nyse_calendar(self):
        for year, days in FULL.items():
            got = pears.nyse_full_holidays(year)
            self.assertEqual(got, set(days), year)

    def test_early_closes_and_ordinary_days_still_run(self):
        for day in EARLY:
            self.assertFalse(pears.is_nyse_full_holiday(day), day)

    def test_new_york_date_not_london(self):
        # 03:28 UTC on 3 July 2026 is still 2 July in New York, and 2 July is open.
        utc = datetime(2026, 7, 3, 3, 28, tzinfo=ZoneInfo("UTC"))
        self.assertFalse(pears.market_holiday_today(utc))
        # The same afternoon in London is the observed Independence Day in New York.
        later = datetime(2026, 7, 3, 15, 0, tzinfo=ZoneInfo("UTC"))
        self.assertTrue(pears.market_holiday_today(later))

    def test_holiday_exits_cleanly_without_rewriting_files(self):
        summary = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "summary.json")
        with open(summary, "rb") as f:
            before = f.read()
        christmas = datetime(2026, 12, 25, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        self.assertEqual(pears.main(now=christmas), 0)
        with open(summary, "rb") as f:
            self.assertEqual(f.read(), before)


if __name__ == "__main__":
    unittest.main()
