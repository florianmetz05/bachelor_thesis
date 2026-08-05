import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# ── Okabe-Ito colours (consistent with plots.py) ─────────────────────────────
_OI_VERMIL = "#D55E00"   # CPI
_OI_BLUE   = "#0072B2"   # bond yield
_DARK      = "#2b2b2b"

SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "plots")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")


def _load(name: str) -> pd.Series:
    path = os.path.join(DATA_DIR, f"{name}.csv")
    df   = pd.read_csv(path, parse_dates=["observation_date"],
                       index_col="observation_date")
    return df[df.columns[0]].dropna()



def plot_bond_yield_trend(save_path: str | None = None) -> None:
    # shows how differencing works for removing trends, used in slide "stationarity and differencing"

    bond = _load("germany_bond_yield").loc["1974-07":"2019-12"]
    diff = bond.diff().dropna()

    sns.set_theme(style="white", font_scale=1.05)
    fig, ax1 = plt.subplots(figsize=(10, 5))

    sns.lineplot(x=bond.index, y=bond.values, color=_OI_BLUE, linewidth=1.5, ax=ax1, label="Level")

    ax2 = ax1.twinx()
    ax2.plot(diff.index, diff.values, color=_OI_BLUE, linewidth=1.0,
             linestyle=":", alpha=0.6, label="First difference")
    ax2.set_ylabel("Δ Yield (pp)", fontsize=11, color=_OI_BLUE, alpha=0.7)
    ax2.tick_params(axis="y", labelcolor=_OI_BLUE)
    ax2.axhline(0, color=_DARK, linewidth=0.6, linestyle="--")

    ax1.set_title("Germany — Government Bond Yield 10Y", fontsize=11)
    ax1.set_xlabel("Year", fontsize=11)
    ax1.set_ylabel("Yield (%)", fontsize=11)
    ax1.xaxis.set_major_locator(mdates.YearLocator(5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.set_xlim(bond.index[0], bond.index[-1])

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, framealpha=0.8)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    plot_bond_yield_trend(
        save_path=os.path.join(SAVE_DIR, "bond_yield_trend.png")
    )