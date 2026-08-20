import os
import numpy as np
import pandas as pd
from fredapi import Fred
from statsmodels.tsa.stattools import adfuller

try:
    from dotenv import load_dotenv
    load_dotenv()  # reads a local .env file into os.environ, if one exists
except ImportError:
    pass  # python-dotenv is optional; env vars can also be exported directly

# Was hardcoded here before 2026-08-05 — moved to an env var so the key doesn't
# end up in git history. fredapi.Fred() already falls back to os.environ['FRED_API_KEY']
# on its own when api_key=None, so no explicit read is needed here; this constant
# is kept only so fetch_all()'s error message can point at what's missing.
FRED_API_KEY = os.environ.get("FRED_API_KEY")

# seasonally adjusted
EU_UNEMPLOYMENT = {
    "austria_unemployment":     "LRHUTTTTATM156S",
    "belgium_unemployment":     "LRHUTTTTBEM156S",
    "denmark_unemployment":     "LRHUTTTTDKM156S",
    "finland_unemployment":     "LRHUTTTTFIM156S",
    "france_unemployment":      "LRHUTTTTFRM156S",
    "germany_unemployment":     "LRHUTTTTDEM156S",
    "greece_unemployment":      "LRHUTTTTGRM156S",
    "ireland_unemployment":     "LRHUTTTTIEM156S",
    "italy_unemployment":       "LRHUTTTTITM156S",
    "latvia_unemployment":      "LVALRHUTTTTSTSAM",
    "lithuania_unemployment":   "LTULRHUTTTTSTSAM",
    "luxembourg_unemployment":  "LRHUTTTTLUM156S",
    "netherlands_unemployment": "LRHUTTTTNLM156S",
    "poland_unemployment":      "LRHUTTTTPLM156S",
    "portugal_unemployment":    "LRHUTTTTPTM156S",
    "spain_unemployment":       "LRHUTTTTESM156S",
    "sweden_unemployment":      "LRHUTTTTSEM156S",
}

# yoy
EU_CPI = {
    "austria_cpi":     "CPALTT01ATM659N",
    "belgium_cpi":     "CPALTT01BEM659N",
    "denmark_cpi":     "CPALTT01DKM659N",
    "finland_cpi":     "CPALTT01FIM659N",
    "france_cpi":      "CPALTT01FRM659N",
    "germany_cpi":     "CPALTT01DEM659N",
    "greece_cpi":      "CPALTT01GRM659N",
    "ireland_cpi":     "CPALTT01IEM659N",
    "italy_cpi":       "CPALTT01ITM659N",
    "latvia_cpi":      "CP0000LVM086NEST",
    "lithuania_cpi":   "CP0000LTM086NEST",
    "luxembourg_cpi":  "CPALTT01LUM659N",
    "netherlands_cpi": "CPALTT01NLM659N",
    "poland_cpi":      "CPALTT01PLM659N",
    "portugal_cpi":    "CPALTT01PTM659N",
    "spain_cpi":       "CPALTT01ESM659N",
    "sweden_cpi":      "CPALTT01SEM659N",
}

# not seasonally adjusted
EU_BOND_YIELD = {
    "austria_bond_yield":     "IRLTLT01ATM156N",
    "belgium_bond_yield":     "IRLTLT01BEM156N",
    "denmark_bond_yield":     "IRLTLT01DKM156N",
    "finland_bond_yield":     "IRLTLT01FIM156N",
    "france_bond_yield":      "IRLTLT01FRM156N",
    "germany_bond_yield":     "IRLTLT01DEM156N",
    "greece_bond_yield":      "IRLTLT01GRM156N",
    "ireland_bond_yield":     "IRLTLT01IEM156N",
    "italy_bond_yield":       "IRLTLT01ITM156N",
    "latvia_bond_yield":      "LVAIRLTLT01STM",
    "lithuania_bond_yield":   "LTUIRLTLT01STM",
    "luxembourg_bond_yield":  "IRLTLT01LUM156N",
    "netherlands_bond_yield": "IRLTLT01NLM156N",
    "poland_bond_yield":      "IRLTLT01PLM156N",
    "portugal_bond_yield":    "IRLTLT01PTM156N",
    "spain_bond_yield":       "IRLTLT01ESM156N",
    "sweden_bond_yield":      "IRLTLT01SEM156N",
}

# seasonally adjusted
EU_IP = {
    "austria_ip":     "AUTPROINDMISMEI",
    "belgium_ip":     "BELPROINDMISMEI",
    "denmark_ip":     "DNKPROINDMISMEI",
    "finland_ip":     "FINPROINDMISMEI",
    "france_ip":      "FRAPROINDMISMEI",
    "germany_ip":     "DEUPROINDMISMEI",
    "greece_ip":      "GRCPROINDMISMEI",
    "italy_ip":       "ITAPROINDMISMEI",
    "ireland_ip":     "IRLPROINDMISMEI",
    "latvia_ip":      "LVAPRINTO01GPSAM",
    "lithuania_ip":   "LTUPRINTO01GPSAM",
    "luxembourg_ip":  "LUXPROINDMISMEI",
    "netherlands_ip": "NLDPROINDMISMEI",
    "poland_ip":      "POLPROINDMISMEI",
    "portugal_ip":    "PRTPROINDMISMEI",
    "spain_ip":       "ESPPROINDMISMEI",
    "sweden_ip":      "SWEPROINDMISMEI",
}

# seasonally adjusted
EU_RETAIL = {
    "austria_retail":     "AUTSARTMISMEI",
    "belgium_retail":     "BELSARTMISMEI",
    "denmark_retail":     "DNKSARTMISMEI",
    "finland_retail":     "FINSARTMISMEI",
    "france_retail":      "FRASARTMISMEI",
    "germany_retail":     "DEUSARTMISMEI",
    "greece_retail":      "GRCSARTMISMEI",
    "ireland_retail":     "IRLSARTMISMEI",
    "italy_retail":       "ITASARTMISMEI",
    "latvia_retail":      "LVASLRTTO01IXOBSAM",
    "lithuania_retail":   "LTUSLRTTO01IXOBSAM",
    "luxembourg_retail":  "LUXSARTMISMEI",
    "netherlands_retail": "NLDSARTMISMEI",
    "poland_retail":      "POLSARTMISMEI",
    "portugal_retail":    "PRTSARTMISMEI",
    "spain_retail":       "ESPSARTMISMEI",
    "sweden_retail":      "SWESARTMISMEI",
}

# not seasonally adjsuted, domestic
EU_PPI = {
    "austria_ppi":     "AUTPPDMMINMEI",
    "belgium_ppi":     "BELPPDMMINMEI",
    "denmark_ppi":     "DNKPPDMMINMEI",
    "finland_ppi":     "FINPPDMMINMEI",
    "france_ppi":      "FRAPPDMMINMEI",
    "germany_ppi":     "DEUPPDMMINMEI",
    "greece_ppi":      "GRCPPDMMINMEI",
    "ireland_ppi":     "IRLPPDMMINMEI",
    "italy_ppi":       "ITAPPDMMINMEI",
    "luxembourg_ppi":  "LUXPPDMMINMEI",
    "netherlands_ppi": "NLDPPDMMINMEI",
    "poland_ppi":      "POLPPDMMINMEI",
    "portugal_ppi":    "PRTPPDMMINMEI",
    "spain_ppi":       "ESPPPDMMINMEI",
    "sweden_ppi":      "SWEPPDMMINMEI",
}

# seasonally adjusted
EU_CONSUMER_CONFIDENCE = {
    "austria_consumer_confidence":     "CSCICP02ATM460S",
    "belgium_consumer_confidence":     "CSCICP02BEM460S",
    "denmark_consumer_confidence":     "CSCICP02DKM460S",
    "finland_consumer_confidence":     "CSCICP02FIM460S",
    "france_consumer_confidence":      "CSCICP02FRM460S",
    "germany_consumer_confidence":     "CSCICP02DEM460S",
    "greece_consumer_confidence":      "CSCICP02GRM460S",
    "ireland_consumer_confidence":     "CSCICP02IEM460S",
    "italy_consumer_confidence":       "CSCICP02ITM460S",
    "latvia_consumer_confidence":      "LVACSCICP02STSAM",
    "lithuania_consumer_confidence":   "LTUCSCICP02STSAM",
    "luxembourg_consumer_confidence":  "CSCICP02LUM460S",
    "netherlands_consumer_confidence": "CSCICP02NLM460S",
    "poland_consumer_confidence":      "CSCICP02PLM460S",
    "portugal_consumer_confidence":    "CSCICP02PTM460S",
    "spain_consumer_confidence":       "CSCICP02ESM460S",
    "sweden_consumer_confidence":      "CSCICP02SEM460S",
}

# seasonally adjusted
EU_EXPORTS = {
    "austria_exports":     "XTEXVA01ATM664S",
    "belgium_exports":     "XTEXVA01BEM664S",
    "denmark_exports":     "XTEXVA01DKM664S",
    "finland_exports":     "XTEXVA01FIM664S",
    "france_exports":      "XTEXVA01FRM664S",
    "germany_exports":     "XTEXVA01DEM664S",
    "greece_exports":      "XTEXVA01GRM664S",
    "ireland_exports":     "XTEXVA01IEM664S",
    "italy_exports":       "XTEXVA01ITM664S",
    "latvia_exports":      "XTEXVA01LVM664S",
    "lithuania_exports":   "XTEXVA01LTM664S",
    "luxembourg_exports":  "XTEXVA01LUM664S",
    "netherlands_exports": "XTEXVA01NLM664S",
    "poland_exports":      "XTEXVA01PLM664S",
    "portugal_exports":    "XTEXVA01PTM664S",
    "spain_exports":       "XTEXVA01ESM664S",
    "sweden_exports":      "XTEXVA01SEM664S",
}

# combined dict used by fetch_all() — all active series across all variable types.
EU_SERIES = {**EU_UNEMPLOYMENT, **EU_CPI, **EU_BOND_YIELD, **EU_IP,
             **EU_RETAIL, **EU_PPI, **EU_CONSUMER_CONFIDENCE, **EU_EXPORTS}

# series excluded from analysis to extend common window, see data_ranges.png
EXCLUDED_SERIES = {

    "denmark_ip",
    "ireland_ip",
    "latvia_ip",
    "lithuania_ip",
    "poland_ip",

    "latvia_cpi",
    "lithuania_cpi",
    "poland_cpi",

    "greece_bond_yield",
    "latvia_bond_yield",
    "lithuania_bond_yield",
    "poland_bond_yield",

    "latvia_retail",
    "lithuania_retail",
    "luxembourg_retail",  # series break/base year revision in FRED data (2014-2015)

    "austria_ppi",
    "italy_ppi",
    # no data for lithuania and latvia
    "latvia_ppi",
    "lithuania_ppi",
    "poland_ppi",

    "lithuania_consumer_confidence",
    "luxembourg_consumer_confidence",
    "poland_consumer_confidence",

    # no data for lithuania and latvia
    "luxembourg_exports",
    "poland_exports",

    "ireland_cpi",  # quarterly, not monthly, from 1967-1975 (71 missing months within the group window)
    "latvia_consumer_confidence",  # 13-month gap in survey coverage, 2000-04 to 2001-04
}

# creates the folder data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# puts all series into data as a csv
def fetch_all(series: dict[str, str] = EU_SERIES) -> None:

    # download each series from FRED and save to data/{name}.csv

    if not FRED_API_KEY:
        raise RuntimeError(
            "FRED_API_KEY is not set. Create a .env file in the project root "
            "with FRED_API_KEY=your_key_here (see .env.example), or export it "
            "directly: export FRED_API_KEY=your_key_here"
        )

    fred = Fred(api_key=FRED_API_KEY)
    success, failed = [], []

    for name, code in series.items():
        try:
            s = fred.get_series(code)

            # missing values trigger a warning
            if s.isna().any():
                print(f"  ⚠  {name}: {s.isna().sum()} missing value(s) at {s[s.isna()].index.tolist()}")
            s = s.dropna()

            s.index.name = "observation_date"
            df = s.to_frame(name=name)
            out_path = os.path.join(PROCESSED_DIR, f"{name}.csv")
            df.to_csv(out_path)
            print(f"  ✓  {name:25s} ({code})  →  {len(s)} observations")
            success.append(name)
        except Exception as e:
            print(f"  ✗  {name:25s} ({code})  →  {e}")
            failed.append(name)

    print(f"\nDone: {len(success)} series saved, {len(failed)} failed.")
    # prevents printing an empty list of failed fetches
    if failed:
        print(f"Failed: {failed}")

# variable groups expressed as positive index in levels -> take logs
LOG_VAR_TYPES = {"ip", "ppi", "retail", "exports"}

def make_stationary(series_dict: dict[str, np.ndarray],
significance: float = 0.05
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    out_arrays, out_orders = {}, {}

    for name, y in series_dict.items():
        # take logs for given variable groups
        if name.split("_", 1)[1] in LOG_VAR_TYPES:
            y = np.log(y)
        d = 0
        # runs augmented-dickey-fuller test up to 2 times
        while d < 2 and adfuller(y, autolag="AIC")[1] >= significance:
            y = np.diff(y)
            d += 1
        # fills arrays with stationary series and d=0/1/2
        out_arrays[name] = y
        out_orders[name] = d
        print(f"  {name:35s}  I({d})")
    return out_arrays, out_orders

# run data.py directly, otherwise blocked | safeguard
if __name__ == "__main__":
    import sys
    # set target to fetch a single group, optional. example: python src/data.py consumer_confidence
    target = sys.argv[1] if len(sys.argv) > 1 else None
    group_map = {
        "unemployment":          EU_UNEMPLOYMENT,
        "cpi":                   EU_CPI,
        "bond_yield":            EU_BOND_YIELD,
        "ip":                    EU_IP,
        "retail":                EU_RETAIL,
        "ppi":                   EU_PPI,
        "consumer_confidence":   EU_CONSUMER_CONFIDENCE,
        "exports":               EU_EXPORTS,
    }
    if target:
        if target not in group_map:
            print(f"Unknown group '{target}'. Choose from: {list(group_map)}")
        else:
            # fetches all series that match the group name
            variable_group = group_map[target]
            print(f"Fetching {len(variable_group)} {target} series from FRED...\n")
            fetch_all(variable_group)
    else:
        print(f"Fetching all {len(EU_SERIES)} series from FRED...\n")
        fetch_all()
