"""
verify_live_data.py
----------------------
Quick sanity check for the live NHL API path in src/data_loader.py --
run this on a machine with internet access BEFORE relying on
`load_games(refresh=True)` for anything. It fetches just a few days of
real games (fast) and prints them so you can eyeball that the response
shape still matches what `_fetch_live` expects.

    python scripts/verify_live_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.data_loader import _fetch_live, NHL_API_SCORE_URL

# override the season window to just one week for a fast smoke test
TEST_RANGE = {"smoke-test": ("2024-01-08", "2024-01-14")}


def main():
    import src.data_loader as dl
    original_ranges = dl.SEASON_DATE_RANGES
    dl.SEASON_DATE_RANGES = TEST_RANGE
    try:
        print(f"Fetching {TEST_RANGE['smoke-test'][0]} to {TEST_RANGE['smoke-test'][1]} "
              f"from {NHL_API_SCORE_URL}...")
        df = _fetch_live(seasons=["smoke-test"])
    finally:
        dl.SEASON_DATE_RANGES = original_ranges

    if df.empty:
        print("Got 0 games back -- the response shape has likely changed. "
              "Print the raw JSON from a single date to debug:")
        print("  import requests; print(requests.get("
              f"'{NHL_API_SCORE_URL.format(date='2024-01-08')}').json())")
        return

    print(f"\nGot {len(df)} real completed games:")
    with pd.option_context("display.width", 120):
        print(df.head(10))
    print(f"\nColumns: {list(df.columns)}")
    print("\nIf this looks right, you're good to call "
          "load_games(refresh=True, seasons=[...]) for the real seasons.")


if __name__ == "__main__":
    main()
