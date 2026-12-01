"""
Pears - pair trade data for the Pears app (docs/).

Reads the pair list from pears_list.json, pulls up to 2 years of daily prices
for every stock in one go, and runs the same maths as the Musk Pair page
(pairs.py) on each pair. Saves:
  docs/data/<A>-<B>.json   full detail for one pair (chart, tests, today)
  docs/summary.json        one line per pair for the home screen

GitHub runs it every 15 minutes while the US market is open.
You can also run it on your PC:  python pears.py

If Yahoo fails to return a stock, that stock is tried once more.
A pair that still fails keeps its previous numbers, marked stale,
instead of disappearing from the home screen.
"""

import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone, timedelta

import pairs   # the maths lives there

HERE = os.path.dirname(os.path.abspath(__file__))
LIST_FILE = os.path.join(HERE, "pears_list.json")
OUT_DIR = os.path.join(HERE, "docs")
YEARS = 2
RETRY_PAUSE_SEC = 3  # long enough for Yahoo's price cache to unlock


def _nth_weekday(year, month, weekday, n):
    """The nth weekday of a month. weekday: Monday is 0. n starts at 1."""
    first = date(year, month, 1)
    shift = (weekday - first.weekday()) % 7
    return first + timedelta(days=shift + 7 * (n - 1))


def _last_weekday(year, month, weekday):
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year):
    """Easter Sunday on the Gregorian calendar."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d):
    """Saturday is taken on Friday, Sunday on Monday. Weekdays stay put."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def nyse_full_holidays(year):
    """Full-day NYSE closures for a calendar year. Early closes are not included.

    New Year's Day on a Saturday is not observed (NYSE's published rule: 1 Jan 2028
    does not close 31 Dec 2027). Every other Saturday holiday moves to Friday.
    """
    holidays = {
        _nth_weekday(year, 1, 0, 3),          # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),          # Washington's Birthday
        _easter(year) - timedelta(days=2),   # Good Friday
        _last_weekday(year, 5, 0),            # Memorial Day
        _observed(date(year, 6, 19)),         # Juneteenth
        _observed(date(year, 7, 4)),          # Independence Day
        _nth_weekday(year, 9, 0, 1),          # Labor Day
        _nth_weekday(year, 11, 3, 4),         # Thanksgiving
        _observed(date(year, 12, 25)),        # Christmas
    }
    new_year = date(year, 1, 1)
    if new_year.weekday() == 6:               # Sunday -> Monday 2 January
        holidays.add(date(year, 1, 2))
    elif new_year.weekday() != 5:             # a Saturday New Year's is not observed
        holidays.add(new_year)
    return holidays


def is_nyse_full_holiday(day):
    return day in nyse_full_holidays(day.year)


def market_holiday_today(now=None):
    """True when the US market is shut all day. Uses the New York date."""
    from zoneinfo import ZoneInfo
    if now is None:
        now = datetime.now(ZoneInfo("America/New_York"))
    elif now.tzinfo is None:
        now = now.replace(tzinfo=ZoneInfo("America/New_York"))
    else:
        now = now.astimezone(ZoneInfo("America/New_York"))
    return is_nyse_full_holiday(now.date())


def half_life(ratio, mid):
    """Roughly how many trading days a stretch takes to halve (smaller = snaps back faster)."""
    dev = (ratio - mid).dropna()
    if len(dev) < 30:
        return None
    x, y = dev.iloc[:-1].values, dev.iloc[1:].values
    phi = float((x * y).sum() / (x * x).sum())
    if not 0 < phi < 1:
        return None
    return round(-math.log(2) / math.log(phi), 1)


# A pair below this |correlation| barely moves together. At or above SAME_CORR it is
# almost one stock (the two Google share classes). Same cutoffs as docs/index.html.
WEAK_CORR = 0.10
SAME_CORR = 0.98


def weak_note(corr, listed=None):
    """A short warning for a poor pair-trade, or None.

    A note on the pair list wins. Otherwise the correlation decides.
    This does not change the stretch score or the half-life.
    """
    if listed:
        text = str(listed).strip()
        if text:
            if not text.lower().startswith("weak pair"):
                text = "weak pair — " + text
            return text
    if corr is None:
        return None
    try:
        corr = float(corr)
    except (TypeError, ValueError):
        return None
    if math.isnan(corr):
        return None
    if abs(corr) < WEAK_CORR:
        return "weak pair — barely move together"
    if corr >= SAME_CORR:
        return "weak pair — almost the same stock"
    return None


def _yf_download(symbols, start):
    import yfinance as yf
    # A one-stock retry stays single-threaded so a locked price cache can clear.
    kwargs = dict(start=start, interval="1d", auto_adjust=True, progress=False)
    if len(symbols) == 1:
        kwargs["threads"] = False
    return yf.download(list(symbols), **kwargs)


def _close_frame(raw, symbols):
    """Yahoo's table of daily closes, one column per symbol."""
    import pandas as pd
    if raw is None:
        return None
    try:
        close = raw["Close"]
    except Exception:
        return None
    if isinstance(close, pd.Series):
        # one stock comes back as a single column named "Close", not the ticker
        close = close.to_frame(name=symbols[0])
    if not hasattr(close, "columns"):
        return None
    close = close.copy()
    idx = pd.to_datetime(close.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    return close


def _missing_symbols(close, symbols):
    """Stocks with no prices. Yahoo prints the error and leaves the column empty."""
    if close is None:
        return list(symbols)
    missing = []
    cols = set(close.columns)
    for s in symbols:
        if s not in cols or close[s].dropna().empty:
            missing.append(s)
    return missing


def download_closes(symbols, start, download=None, sleep=time.sleep, pause=RETRY_PAUSE_SEC):
    """Daily closes for every symbol. Anything that comes back empty is tried once more."""
    import pandas as pd
    symbols = sorted(set(symbols))
    download = download or _yf_download

    def pull(syms):
        try:
            return _close_frame(download(list(syms), start), list(syms))
        except Exception as e:
            print(f"Yahoo download failed for {', '.join(syms)}: {e}")
            return None

    close = pull(symbols)
    if close is None:
        print(f"Yahoo download failed; retrying once in {pause:g}s")
        sleep(pause)
        close = pull(symbols)
    if close is None:
        return pd.DataFrame(columns=symbols)

    missing = _missing_symbols(close, symbols)
    if missing:
        print(f"{', '.join(missing)} came back empty; retrying once in {pause:g}s")
        sleep(pause)
        extra = pull(missing)
        if extra is not None:
            for s in missing:
                if s in extra.columns and not extra[s].dropna().empty:
                    close[s] = extra[s]
            close = close.sort_index()
    return close


def load_all(symbols):
    import pandas as pd
    import yfinance as yf
    from zoneinfo import ZoneInfo

    start = (datetime.now() - timedelta(days=int(365 * YEARS) + 40)).strftime("%Y-%m-%d")
    close = download_closes(symbols, start)

    if pairs.market_window_now() and len(close):
        today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
        for sym in sorted(set(symbols)):
            for attempt in (1, 2):
                try:
                    close.loc[today, sym] = float(yf.Ticker(sym).fast_info["last_price"])
                    break
                except Exception:
                    if attempt == 1:
                        time.sleep(RETRY_PAUSE_SEC)
        close = close.sort_index()
    return close


def build(close, p):
    import pandas as pd
    a, b = p["a"], p["b"]
    df = close[[a, b]].dropna()
    cutoff = df.index[-1] - pd.Timedelta(days=int(365 * YEARS))
    df = df[df.index >= cutoff]
    if len(df) < pairs.WINDOW + 30:
        raise ValueError(f"only {len(df)} days of prices")

    pairs.A, pairs.B = a, b
    pairs.NAMES = {a: p["na"], b: p["nb"]}
    out = pairs.compute(df)

    ratio = df[a] / df[b]
    mid = ratio.rolling(pairs.WINDOW).mean()
    out["id"] = f"{a}-{b}"
    out["group"] = p.get("group", "")
    out["kind"] = p.get("kind", "twins")
    out["half_life"] = half_life(ratio, mid)
    note = weak_note(out["stats"].get("corr"), p.get("weak"))
    if note:
        out["weak"] = note
    return out


def trusted_bands():
    """The setting the weekly tough test is using for each pair (docs/trust.json)."""
    try:
        with open(os.path.join(OUT_DIR, "trust.json"), encoding="utf-8") as f:
            return {p["id"]: p.get("band_now") for p in json.load(f)["pairs"] if p.get("band_now")}
    except Exception:
        return {}


def summary_row(d, band=None):
    r = d.get("rotation") or {}
    h = d["history"]
    now = r.get("now_holding")
    if band:
        _, _, now = pairs.rotate(h[d["a"]], h[d["b"]], h["z"], band)
        now = {"A": d["a"], "B": d["b"]}.get(now, now)
    # 60-day mini line of the ratio for the home screen
    spark = [v for v in h["ratio"][-60:]]
    row = {
        "id": d["id"], "a": d["a"], "b": d["b"], "names": d["names"], "group": d["group"], "kind": d.get("kind", "twins"),
        "days": d["days"], "from": h["dates"][0], "last_date": d["last_date"],
        "z": d["z"], "signal": d["signal"],
        "corr": d["stats"]["corr"], "corr30": d["stats"]["corr30"], "half_life": d["half_life"],
        "best_band": band or r.get("best_band"), "now_holding": now,
        "test_return": r.get("test_return"), "hold_a": r.get("hold_a"), "hold_b": r.get("hold_b"),
        "hold_mix": r.get("hold_mix"), "tone": r.get("tone"), "verdict": r.get("verdict"),
        "test_trades": r.get("test_trades"), "test_wins": r.get("test_wins"),
        "today": d["today"], "spark": spark,
    }
    if d.get("weak"):
        row["weak"] = d["weak"]
    return row


def previous_rows(path=None):
    """Home-screen rows already published, keyed by pair id."""
    path = path or os.path.join(OUT_DIR, "summary.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}
    rows = data.get("pairs", []) if isinstance(data, dict) else []
    return {row["id"]: row for row in rows if isinstance(row, dict) and row.get("id")}


def keep_previous(pair_id, prev, when, out_dir=None, band=None):
    """The pair's last good row, marked stale, or None if there is nothing to keep.

    Uses the home-screen entry when it exists, otherwise rebuilds one from the
    pair's saved detail file (so a pair dropped by an earlier failed run can come back).
    """
    out_dir = OUT_DIR if out_dir is None else out_dir
    row = prev.get(pair_id)
    path = os.path.join(out_dir, "data", pair_id + ".json")
    detail = None
    try:
        with open(path, encoding="utf-8") as f:
            detail = json.load(f)
    except Exception:
        detail = None
    if row is None and isinstance(detail, dict):
        try:
            row = summary_row(detail, band)
        except Exception as e:
            print(f"{pair_id}: old file could not be reused ({e})")
            row = None
    if row is None:
        print(f"{pair_id}: no earlier data to keep")
        return None
    saved = [t for t in (
        row.get("stale_since"),
        detail.get("stale_since") if isinstance(detail, dict) else None,
    ) if t]
    since = min(saved) if saved else when
    row = dict(row)
    row["stale"] = True
    row["stale_since"] = since
    if isinstance(detail, dict):
        detail["stale"] = True
        detail["stale_since"] = since
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(detail, f, separators=(",", ":"))
        except Exception as e:
            print(f"{pair_id}: could not mark the old file stale ({e})")
    print(f"{pair_id}: keeping previous data (stale since {since})")
    return row


def collect_rows(plist, close, prev, when, out_dir=None, bands=None):
    """One home-screen row per pair. A pair that fails keeps its previous row."""
    out_dir = OUT_DIR if out_dir is None else out_dir
    bands = bands or {}
    os.makedirs(os.path.join(out_dir, "data"), exist_ok=True)
    rows = []
    for p in plist:
        pair_id = f"{p['a']}-{p['b']}"
        try:
            d = build(close, p)
        except Exception as e:
            print(f"{p['a']}/{p['b']} failed: {e}")
            kept = keep_previous(pair_id, prev, when, out_dir, bands.get(pair_id))
            if kept:
                rows.append(kept)
            continue
        with open(os.path.join(out_dir, "data", d["id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(d, f, separators=(",", ":"))
        rows.append(summary_row(d, bands.get(d["id"])))
        print(f"{d['id']}: {d['days']} days, in step {d['stats']['corr']}, test {rows[-1]['test_return']} ({rows[-1]['verdict']})")
    return rows


def main(now=None):
    # A full-day US holiday has no new prices. Leave the published files alone and
    # exit 0, so the GitHub job stays green and does not commit an empty update.
    # Early closes (the Friday after Thanksgiving, Christmas Eve) still update.
    if market_holiday_today(now):
        print("US market holiday - leaving the published numbers as they are.")
        return 0
    # Always update: GitHub's timer is unreliable, so any run that does fire should
    # refresh the numbers (outside market hours that means the latest closing prices).
    with open(LIST_FILE, encoding="utf-8") as f:
        plist = json.load(f)
    close = load_all([s for p in plist for s in (p["a"], p["b"])])

    tb = trusted_bands()
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = collect_rows(plist, close, previous_rows(), when, OUT_DIR, tb)

    if not rows:
        print("No pairs worked - keeping the old files.")
        return 1
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "prices_date": max(r["last_date"] for r in rows), "market_open": pairs.market_window_now(),
                   "pairs": rows},
                  f, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
