"""
fred_tools.py
-------------
Unified FRED utility script. Run from the project root.

Subcommands
-----------
  search   <query>          Text-search FRED for monthly series
  probe    <code> [codes…]  Probe one or more series codes directly
  fetch    [group]          Download series to data/
                              group: one of unemployment | cpi | bond_yield |
                                     ip | str | retail | ppi | consumer_confidence
                                     (omit to fetch everything)
  find-cc                   Probe all 17 EU consumer confidence codes

Examples
--------
  python scripts/fred_tools.py search "germany consumer confidence"
  python scripts/fred_tools.py probe CSCICP02DEM460S CSCICP03DEM665S
  python scripts/fred_tools.py fetch consumer_confidence
  python scripts/fred_tools.py fetch
  python scripts/fred_tools.py find-cc
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import requests
from fredapi import Fred

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Config ────────────────────────────────────────────────────────────────────
# Was hardcoded here before 2026-08-05, duplicating the same key in src/data.py.
# Now read once from the environment (see .env.example) instead of living in
# two places in the source.
FRED_API_KEY = os.environ.get("FRED_API_KEY")
DATA_DIR     = Path(__file__).parent.parent / "data" / "processed"

# Allow importing from src/
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import (
    EU_UNEMPLOYMENT, EU_CPI, EU_BOND_YIELD, EU_IP,
    EU_RETAIL, EU_PPI, EU_CONSUMER_CONFIDENCE, EU_EXPORTS, EU_SERIES,
)

GROUP_MAP = {
    "unemployment":        EU_UNEMPLOYMENT,
    "cpi":                 EU_CPI,
    "bond_yield":          EU_BOND_YIELD,
    "ip":                  EU_IP,
    "retail":              EU_RETAIL,
    "ppi":                 EU_PPI,
    "consumer_confidence": EU_CONSUMER_CONFIDENCE,
    "exports":             EU_EXPORTS,
}

# Consumer confidence — 2-letter ISO codes and FRED overrides for LV/LT
CC_COUNTRY_CODES = {
    "austria":     "AT", "belgium":     "BE", "denmark":    "DK",
    "finland":     "FI", "france":      "FR", "germany":    "DE",
    "greece":      "GR", "ireland":     "IE", "italy":      "IT",
    "latvia":      "LV", "lithuania":   "LT", "luxembourg": "LU",
    "netherlands": "NL", "poland":      "PL", "portugal":   "PT",
    "spain":       "ES", "sweden":      "SE",
}
CC_OVERRIDES = {
    "latvia":    ["LVACSCICP02STSAM"],
    "lithuania": ["LTUCSCICP02STSAM"],
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _api_get(endpoint: str, params: dict) -> dict:
    params = {"api_key": FRED_API_KEY, "file_type": "json", **params}
    r = requests.get(f"https://api.stlouisfed.org/fred/{endpoint}",
                     params=params, timeout=10)
    return r.json()


def probe_series(code: str) -> dict | None:
    data = _api_get("series", {"series_id": code})
    seriess = data.get("seriess", [])
    return seriess[0] if seriess else None


def search_fred(query: str, limit: int = 10) -> list:
    data = _api_get("series/search", {
        "search_text": query,
        "limit":       limit,
        "order_by":    "popularity",
        "sort_order":  "desc",
    })
    return data.get("seriess", [])


def _print_meta(meta: dict, prefix: str = "  ✓") -> None:
    sid   = meta.get("id", "")
    freq  = meta.get("frequency_short", "")
    start = meta.get("observation_start", "")[:10]
    end   = meta.get("observation_end",   "")[:10]
    title = meta.get("title", "")[:70]
    print(f"{prefix}  {sid:<32} [{freq}]  {start} → {end}")
    print(f"      {title}")


# ── Subcommands ───────────────────────────────────────────────────────────────

def cmd_search(args):
    query = " ".join(args.query)
    print(f"\nSearching FRED: '{query}'\n" + "─" * 70)
    results = search_fred(query, limit=args.limit)
    if not results:
        print("  No results.")
        return
    for s in results:
        _print_meta(s, prefix="  ")


def cmd_probe(args):
    print()
    for code in args.codes:
        meta = probe_series(code)
        if meta:
            _print_meta(meta, prefix="✓")
        else:
            print(f"✗  {code}  — not found on FRED")


def cmd_fetch(args):
    if args.group:
        if args.group not in GROUP_MAP:
            print(f"Unknown group '{args.group}'. Choose from: {list(GROUP_MAP)}")
            sys.exit(1)
        series = GROUP_MAP[args.group]
        label  = args.group
    else:
        series = EU_SERIES
        label  = "all"

    print(f"\nFetching {len(series)} {label} series from FRED …\n")
    fred = Fred(api_key=FRED_API_KEY)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    success, failed = [], []

    for name, code in series.items():
        try:
            s = fred.get_series(code).dropna()
            s.index = pd.to_datetime(s.index)
            s.index.name = "observation_date"
            df = s.to_frame(name=name)
            df.to_csv(DATA_DIR / f"{name}.csv")
            print(f"  ✓  {name:<35} ({code})  {len(s)} obs")
            success.append(name)
        except Exception as e:
            print(f"  ✗  {name:<35} ({code})  {e}")
            failed.append(name)

    print(f"\nDone: {len(success)} saved, {len(failed)} failed.")
    if failed:
        print(f"Failed: {failed}")


def cmd_find_cc(args):
    """Probe all 17 EU consumer confidence codes and print a summary."""
    countries = list(CC_COUNTRY_CODES)
    print("=" * 70)
    print("CONSUMER CONFIDENCE — DIRECT PROBE (OECD MEI patterns)")
    print("=" * 70)

    summary = {}
    for country in countries:
        cc2  = CC_COUNTRY_CODES[country]
        candidates = CC_OVERRIDES.get(country, [
            f"CSCICP03{cc2}M665S",   # amplitude-adjusted — preferred
            f"CSCICP02{cc2}M460S",   # consumer opinion surveys — fallback
        ])
        print(f"\n  {country.upper()}")
        found = []
        for code in candidates:
            meta = probe_series(code)
            if meta:
                _print_meta(meta, prefix="    ✓")
                found.append(code)
        if not found:
            print("    ✗  no direct match — falling back to text search")
            results = search_fred(f"CSCICP {country} consumer confidence", limit=5)
            for s in results:
                _print_meta(s, prefix="    ?")
            if not results:
                print("    ✗  no text search results either")
        summary[country] = found

    print("\n\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'Country':<14} {'Best code':<32} Status")
    print("  " + "─" * 60)
    for country, codes in summary.items():
        if codes:
            print(f"  {country:<14} {codes[0]:<32} ✓")
        else:
            print(f"  {country:<14} {'—':<32} ✗ needs manual check")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="fred_tools.py",
        description="FRED utility: search, probe, fetch, find-cc",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # search
    p_search = sub.add_parser("search", help="Text-search FRED for series")
    p_search.add_argument("query", nargs="+", help="Search terms")
    p_search.add_argument("-n", "--limit", type=int, default=10,
                          help="Max results (default 10)")

    # probe
    p_probe = sub.add_parser("probe", help="Check one or more series codes directly")
    p_probe.add_argument("codes", nargs="+", help="FRED series ID(s)")

    # fetch
    p_fetch = sub.add_parser("fetch", help="Download series to data/")
    p_fetch.add_argument("group", nargs="?", default=None,
                         help=f"Variable group: {list(GROUP_MAP)} (omit for all)")

    # find-cc
    sub.add_parser("find-cc", help="Probe all 17 EU consumer confidence codes")

    args = parser.parse_args()

    if not FRED_API_KEY:
        sys.exit(
            "FRED_API_KEY is not set. Create a .env file in the project root "
            "with FRED_API_KEY=your_key_here (see .env.example), or export it "
            "directly: export FRED_API_KEY=your_key_here"
        )

    {"search": cmd_search, "probe": cmd_probe,
     "fetch":  cmd_fetch,  "find-cc": cmd_find_cc}[args.cmd](args)


if __name__ == "__main__":
    main()
