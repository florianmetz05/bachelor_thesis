import os
import glob
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.font_manager as fm
import seaborn as sns

# LM Roman's small-text optical size (8pt design): thicker strokes than a
# scaled-down 10pt face, matching how LaTeX itself sets footnote-sized text.
def _find_font(*filenames: str) -> str | None:
    for fname in filenames:
        hits = glob.glob(f"/usr/share/texmf/**/{fname}", recursive=True)
        if hits:
            return hits[0]
    return None

_LM_ROMAN_8_BOLD = _find_font("lmroman8-bold.otf")

try:
    from src.data import EXCLUDED_SERIES
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data import EXCLUDED_SERIES

# define color palette
_OI_ORANGE = "#E69F00"
_OI_SKY    = "#56B4E9"
_OI_GREEN  = "#009E73"
_OI_YELLOW = "#e6c800"
_OI_BLUE   = "#0072B2"
_OI_VERMIL = "#D55E00"
_OI_PURPLE = "#CC79A7"
_OI_GREY   = "#999999"

_BAR_BLUE = "#A0BCE8"   # single blue used by the lag-selection figures
_DARK = "#2b2b2b"
_GREY = "#c8c8c8"

PAL_VAR = {
    "bond_yield":          _OI_BLUE,
    "cpi":                 _OI_VERMIL,
    "unemployment":        _OI_SKY,
    "ip":                  _OI_GREEN,
    "retail":              _OI_PURPLE,
    "ppi":                 _OI_YELLOW,
    "consumer_confidence": _OI_GREY,
    "exports":             _OI_ORANGE,
}

LABEL_VAR = {
    "bond_yield":          "Government Bond Yield 10Y",
    "cpi":                 "CPI Inflation (YoY %)",
    "unemployment":        "Unemployment",
    "ip":                  "ln(Industrial Production)",
    "retail":              "ln(Retail Sales)",
    "ppi":                 "ln(PPI)",
    "consumer_confidence": "Consumer Confidence",
    "exports":             "ln(Exports)",
}

# heatmap: red = p ≤ 0.05 (reject null), blue = p > 0.05 (fail to reject).
_CMAP_MSFE = mcolors.ListedColormap(["#E8A0A0", "#A0BCE8"])   # binary: sig / not-sig

sns.set_theme(style="whitegrid", font_scale=1.05)

def plot_msfe_heatmap(
    combined: pd.DataFrame,
    df_factor_boot: pd.DataFrame | None = None,
    integration_orders: "dict[str, int] | None" = None,
    n_train: int = 120,
    save_path: str | None = None,
) -> None:

    df = combined.copy()
    df["var_type"] = df["series"].str.split("_", n=1).str[1]

    horizons         = sorted(df["horizon"].unique())
    var_types        = _var_order(df["var_type"].unique())
    criteria_order   = ["aic", "bic", "p4", "p12"]
    criteria_present = [c for c in criteria_order if c in combined["criterion"].unique()]

    obs_col = "median_ratio_obs"

    h_min = min(horizons)

    # All text (titles, ticks, axis labels) is set in the same Computer Modern
    # face that mathtext's 'cm' fontset uses for the annotated numbers, so the
    # figure reads as a single font. cmr10 ships with matplotlib, so this needs
    # no system font lookup; unicode_minus is off because cmr10 has no U+2212.
    _rc = {"font.family": "cmr10",
           "font.weight": "normal", "axes.titleweight": "normal",
           "axes.labelweight": "normal", "mathtext.fontset": "cm",
           "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}

    with plt.rc_context(_rc):
        # grid layout: 2 columns, 4 rows
        N_COLS, N_ROWS = 2, 4
        fig, axes = plt.subplots(
            N_ROWS, N_COLS,
            figsize=(N_COLS * 5.0, N_ROWS * 3.3),
            gridspec_kw={"hspace": 0.45, "wspace": 0.12},
        )
        axes_flat = axes.flatten()

        for idx, vt in enumerate(var_types):
            ax = axes_flat[idx]

            # metadata for subplot title.
            sub_vt = df[df["var_type"] == vt]
            n      = sub_vt["series"].nunique()
            nf_max = sub_vt[sub_vt["horizon"] == h_min]["n_forecasts"].max() \
                     if "n_forecasts" in sub_vt.columns else np.nan
            window     = int(n_train + nf_max + h_min - 1) if not np.isnan(nf_max) else None
            window_str = f", {window} months" if window is not None else ""
            ax.set_title(
                f"{LABEL_VAR.get(vt, vt)}\n(n={n}{window_str})",
                fontsize=14, pad=6,
            )

            # build ratio matrix and p-value matrix for this variable type.
            n_crit = len(criteria_present)
            ratio_mat = np.full((n_crit, len(horizons)), np.nan)
            pval_mat  = np.full((n_crit, len(horizons)), np.nan)
            annot     = np.empty((n_crit, len(horizons)), dtype=object)

            boot_vt = df_factor_boot[
                (df_factor_boot["criterion"].isin(criteria_present)) &
                (df_factor_boot["var_type"] == vt)
            ]

            for r, crit in enumerate(criteria_present):
                sub_vc    = sub_vt[sub_vt["criterion"] == crit]
                boot_vc = boot_vt[boot_vt["criterion"] == crit]

                for c, h in enumerate(horizons):
                    # ratio value.
                    if h in boot_vc["horizon"].values:
                        v = boot_vc.loc[boot_vc["horizon"] == h, obs_col].values[0]
                        p = boot_vc.loc[boot_vc["horizon"] == h, "p_value_factor"].values[0]
                    else:
                        v = sub_vc[sub_vc["horizon"] == h]["msfe_ratio"].mean()
                        p = np.nan
                    ratio_mat[r, c] = v
                    pval_mat[r, c]  = p
                    # Render values in LaTeX's math font (mathtext, 'cm' fontset).
                    v_str = f"${v:.3f}$" if not np.isnan(v) else "$-$"
                    annot[r, c] = f"{v_str}\n$({p:.3f})$" if not np.isnan(p) else v_str

            crit_display = {"aic": "AIC", "bic": "BIC", "p4": "AR(4)", "p12": "AR(12)"}
            crit_labels = [crit_display.get(c, c) for c in criteria_present]
            # binary: 0 = significant (p ≤ 0.05, red), 1 = not significant (blue).
            color_data = np.where(pval_mat <= 0.05, 0.0, 1.0)
            hm_extra   = dict(vmin=0.0, vmax=1.0)
            color_df = pd.DataFrame(color_data, index=crit_labels, columns=horizons)

            show_ylabels = idx % N_COLS == 0
            hm_kwargs = dict(
                annot=annot, fmt="", cmap=_CMAP_MSFE,
                linewidths=0.5, linecolor="white", ax=ax,
                annot_kws={"size": 12}, cbar=False,
                yticklabels=show_ylabels, xticklabels=horizons, square=False,
                **hm_extra,
            )
            sns.heatmap(color_df, **hm_kwargs)
            ax.grid(False)

            # only label axes on the edges.
            if idx // N_COLS == N_ROWS - 1 or idx + N_COLS >= len(var_types):
                ax.set_xlabel("Horizon", fontsize=14)
            else:
                ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(axis="x", labelsize=14)
            ax.tick_params(axis="y", labelsize=14, rotation=0)

        # Hide any unused cells.
        for idx in range(len(var_types), N_COLS * N_ROWS):
            axes_flat[idx].set_visible(False)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"saved heatmap to {save_path}")
        plt.close()



def plot_forecast_vs_actual(
    series_name: str,
    y: "np.ndarray",
    df_direct: pd.DataFrame,
    df_iterated: pd.DataFrame,
    horizon: int,
    criterion: str = "aic",
    integration_order: int = 1,
    n_train: int = 120,
    dates: "pd.DatetimeIndex | None" = None,
    y_levels: "np.ndarray | None" = None,
    save_path: str | None = None,
) -> None:
    # Rolling forecasts vs actual for one series at one horizon.
    # If y_levels is supplied, back-transforms forecasts to levels for display only.

    t_orig = df_direct["t"].values
    t_vals = t_orig + horizon

    if dates is not None:
        x_full_diff = dates[-len(y):]
        x_subset    = x_full_diff[t_vals]
        offset      = len(dates) - len(y)
    else:
        x_full_diff = np.arange(len(y))
        x_subset    = t_vals
        offset      = 0

    if y_levels is not None:
        lev         = np.asarray(y_levels, dtype=float)
        y_plot_full = lev
        actual_plot = lev[t_vals + offset]
        # df["forecast"] is already a proxy level (cs[t+1] + forecast_diff) from
        # rolling_forecast, so adding lev[...] again would double-count the anchor.
        # df["error"] is anchor-free (= actual_diff - forecast_diff), so recover the
        # level forecast as actual_level - error.
        fc_direct   = actual_plot - df_direct["error"].values
        fc_iterated = actual_plot - df_iterated["error"].values
        x_full_plot = dates if dates is not None else np.arange(len(lev))
        var_type    = series_name.split("_", 1)[1] if "_" in series_name else series_name
        ylabel      = LABEL_VAR.get(var_type, var_type)
        fmt         = (plt.FuncFormatter(lambda val, _: f"{val:.1f}%")
                       if "unemployment" in series_name
                       else plt.FuncFormatter(lambda val, _: f"{val:.2f}"))
    else:
        y_plot_full = np.asarray(y, dtype=float)
        actual_plot = df_direct["actual"].values
        fc_direct   = df_direct["forecast"].values
        fc_iterated = df_iterated["forecast"].values
        x_full_plot = x_full_diff
        ylabel      = f"{horizon}-month cumulative change (pp)"
        fmt         = plt.FuncFormatter(lambda val, _: f"{val:+.2f}")

    fig, ax = plt.subplots(figsize=(13, 5.5))

    # Full series: dim in training window, full opacity in evaluation window. No legend entry.
    split = np.searchsorted(x_full_plot, x_subset[0])
    ax.axvspan(x_full_plot[0], x_full_plot[n_train], color="grey", alpha=0.10, zorder=0, label="Training window")
    ax.plot(x_full_plot[:split + 1], y_plot_full[:split + 1], color=_DARK, linewidth=0.9, alpha=0.3, zorder=1)
    ax.plot(x_full_plot[split:],     y_plot_full[split:],     color=_DARK, linewidth=0.9, alpha=1.0, zorder=1)

    ax.plot(x_subset,   actual_plot,  color=_DARK,    linewidth=1.6, alpha=0.5, label="Actual",        zorder=2)
    ax.plot(x_subset,   fc_direct,    color=_OI_BLUE, linewidth=1.6, alpha=0.5, label="Direct",        zorder=2)
    ax.plot(x_subset,   fc_iterated,  color=_OI_VERMIL, linewidth=1.6, alpha=0.5, label="Iterated",    zorder=2)

    ax.set_title(
        f"{series_name.split('_', 1)[0].capitalize()} {LABEL_VAR.get(series_name.split('_', 1)[1], series_name.split('_', 1)[1])} | h={horizon} | {criterion.upper()}",
        fontsize=13,
    )
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.yaxis.set_major_formatter(fmt)
    ax.legend(fontsize=9, framealpha=0.8)

    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved forecast plot to {save_path}")
    plt.close()

def plot_horizon_scatter(combined: pd.DataFrame, save_path: str | None = None) -> None:
    # Rolling OOS MSFE ratios from combined_final.csv -- the actual experiment results.
    # One lean boxplot per lag rule per horizon (4 lag rules x 4 horizons = 16
    # boxes), each built from that lag rule's 8 variable-group medians at that
    # horizon. Dispersion is shown through the box/whiskers rather than
    # individual points or a KDE-based violin, which would be unreliable at
    # n=8. A black line tracks the overall mean (across all 4 lag rules and
    # 8 groups) at each horizon, as in the previous version of this figure.
    # Styled to match the other results boxplots: Computer Modern text at
    # size 17, dark median line, diamond mean marker.

    df = combined.copy()
    df["var_type"] = df["series"].str.split("_", n=1).str[1]
    crit_label = {"aic": "AIC", "bic": "BIC", "p4": "AR(4)", "p12": "AR(12)"}
    crit_color = {"aic": _OI_BLUE, "bic": _OI_VERMIL, "p4": _OI_GREEN, "p12": _OI_ORANGE}
    order = [c for c in ["aic", "bic", "p4", "p12"] if c in df["criterion"].unique()]

    group_median = (
        df.groupby(["criterion", "var_type", "horizon"])["msfe_ratio"]
        .median()
        .reset_index()
    )
    horizons = sorted(group_median["horizon"].unique())
    # Overall average across the four lag rules and 8 groups at each horizon.
    overall = group_median.groupby("horizon")["msfe_ratio"].mean().reset_index()

    _rc = {"font.family": "cmr10",
           "font.weight": "normal", "axes.titleweight": "normal",
           "axes.labelweight": "normal", "mathtext.fontset": "cm",
           "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}

    # Evenly spaced categorical slots for the horizons, so the four dodged
    # boxes per horizon stay legible regardless of the (very unequal) gaps
    # between the actual 3/6/12/24-month values.
    n_crit  = len(order)
    box_w   = 0.08
    offsets = (np.arange(n_crit) - (n_crit - 1) / 2) * (box_w * 1.15)

    with plt.rc_context(_rc):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

        for ci, c in enumerate(order):
            color = crit_color.get(c, _OI_GREY)
            data, positions = [], []
            for hi, h in enumerate(horizons):
                vals = group_median.loc[
                    (group_median["criterion"] == c) & (group_median["horizon"] == h),
                    "msfe_ratio",
                ].values
                data.append(vals)
                positions.append(hi + offsets[ci])

            bp = ax.boxplot(
                data, positions=positions, widths=box_w, patch_artist=True, zorder=2,
                medianprops=dict(color=_DARK, linewidth=1.4),
                whiskerprops=dict(color=_DARK, linewidth=0.9),
                capprops=dict(color=_DARK, linewidth=0.9),
                flierprops=dict(marker="o", markersize=0, alpha=0),
                showmeans=True,
                meanprops=dict(marker="D", markerfacecolor=_DARK, markeredgecolor="white",
                                markeredgewidth=0.6, markersize=5, zorder=4),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
                patch.set_edgecolor(_DARK)
                patch.set_linewidth(0.9)

        # Overall mean across all 4 lag rules and 8 groups, tracked across horizons.
        ax.plot(range(len(horizons)), overall["msfe_ratio"], color="black",
                linestyle="--", linewidth=1.8, alpha=0.35, zorder=3)
        ax.scatter(range(len(horizons)), overall["msfe_ratio"], color="black",
                   s=48, edgecolor="white", linewidth=0.6, zorder=4)

        ax.set_xlabel("Horizon (months)", fontsize=17)
        ax.set_ylabel(r"Median MSFE Ratio $\widetilde{\mathcal{R}}_h$", fontsize=17)
        ax.set_xticks(range(len(horizons)))
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlim(-0.6, len(horizons) - 0.4)
        ax.tick_params(axis="both", labelsize=17)
        ax.grid(axis="y", linewidth=0.5, alpha=0.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)

        # Legend below the axes: keeping it out of the plot area but not
        # beside it holds the figure to the same width as the other results
        # figures, so all of them print at the same text size.
        handles = [mpatches.Patch(facecolor=crit_color.get(c, _OI_GREY), alpha=0.55,
                                   edgecolor=_DARK, linewidth=0.9, label=crit_label.get(c, c))
                   for c in order]
        handles.append(mlines.Line2D([], [], color=_DARK, linewidth=1.4, label="Median"))
        handles.append(mlines.Line2D([], [], marker="D", color="none", markerfacecolor=_DARK,
                                     markeredgecolor="white", markeredgewidth=0.6,
                                     markersize=5, label="Mean (per box)"))
        handles.append(mlines.Line2D([], [], linestyle="none", marker="o",
                                     markersize=9, markerfacecolor="black",
                                     markeredgecolor="white", label="Overall mean"))
        ax.legend(handles=handles, fontsize=14, framealpha=0.9,
                  loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4,
                  frameon=True, handletextpad=0.5, columnspacing=1.4)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"saved horizon scatter to {save_path}")
        plt.close()


def plot_individual_ratios(combined: pd.DataFrame, save_path: str | None = None) -> None:
    # Per-series MSFE ratio heatmap: country × horizon, AIC only.
    # Diverging colormap centred at 1.0: red > 1 (iterated wins), blue < 1 (direct wins).

    df = combined[combined["criterion"] == "aic"].copy()
    df["var_type"] = df["series"].str.split("_", n=1).str[1]
    df["country"]  = df["series"].str.split("_", n=1).str[0].str.capitalize()
    df["label"]    = df["country"] + " — " + df["var_type"].map(lambda x: LABEL_VAR.get(x, x))

    horizons = sorted(df["horizon"].unique())
    pivot = df.pivot(index="label", columns="horizon", values="msfe_ratio")
    pivot = pivot[horizons]
    # sort by var_type then country
    order = df.drop_duplicates("label").sort_values(["var_type","label"]).set_index("label").index
    pivot = pivot.loc[[l for l in order if l in pivot.index]]

    vmax = max(abs(pivot.values[~np.isnan(pivot.values)] - 1).max(), 0.01)
    cmap = sns.diverging_palette(220, 20, as_cmap=True)   # blue=direct wins, red=iterated wins

    fig_h = max(8, len(pivot) * 0.28)
    fig, ax = plt.subplots(figsize=(7, fig_h))

    sns.heatmap(
        pivot, ax=ax, cmap=cmap, center=1.0,
        vmin=1 - vmax, vmax=1 + vmax,
        annot=True, fmt=".3f", annot_kws={"size": 7},
        linewidths=0.4, linecolor="#dddddd",
        cbar_kws={"label": "MSFE Ratio (Direct / Iterated)", "shrink": 0.5},
    )
    ax.set_xlabel("Horizon (months)", fontsize=11)
    ax.set_ylabel("")
    ax.set_title("MSFE Ratio per Series and Horizon — AIC Lag Selection\n"
                 "(blue < 1: direct wins, red > 1: iterated wins)", fontsize=11)
    ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved individual ratio heatmap to {save_path}")
    plt.close()


def plot_data_ranges(
    data_dir: str | Path = "data",
    save_path: str | None = None,
) -> None:
    # 8-panel horizontal bar chart showing data availability per country,
    # one panel per variable group.  Each group uses its Okabe-Ito colour.
    # Grey bars = excluded from analysis.  Dashed red lines = analysis window.

    data_dir   = Path(data_dir)
    CUTOFF     = pd.Timestamp("2026-06-01")
    WINDOW_END = pd.Timestamp("2019-12-01")

    VARIABLE_GROUPS = [
        ("unemployment",        "Unemployment Rate"),
        ("cpi",                 "CPI Inflation (YoY %)"),
        ("bond_yield",          "Government Bond Yield 10Y"),
        ("ip",                  "ln(Industrial Production)"),
        ("retail",              "ln(Retail Sales)"),
        ("ppi",                 "ln(PPI)"),
        ("consumer_confidence", "Consumer Confidence"),
        ("exports",             "ln(Exports)"),
    ]

    # Series with no FRED data that should still appear as labelled placeholders.
    NO_DATA_PLACEHOLDERS: dict[str, list[str]] = {
        "exports": ["latvia_exports", "lithuania_exports"],
        "ppi":     ["latvia_ppi",     "lithuania_ppi"],
    }

    def _load_ranges(suffix: str) -> pd.DataFrame:
        records = []
        found   = set()
        for f in sorted(data_dir.glob(f"*_{suffix}.csv")):
            name    = f.stem
            country = name.replace(f"_{suffix}", "").replace("_", " ").title()
            df = pd.read_csv(f, parse_dates=["observation_date"])
            records.append({
                "country":  country,
                "name":     name,
                "start":    df["observation_date"].min(),
                "end":      min(df["observation_date"].max(), CUTOFF),
                "excluded": name in EXCLUDED_SERIES,
            })
            found.add(name)
        # Add label-only placeholders for series not available on FRED.
        for name in NO_DATA_PLACEHOLDERS.get(suffix, []):
            if name not in found:
                country = name.replace(f"_{suffix}", "").replace("_", " ").title()
                records.append({
                    "country":  country,
                    "name":     name,
                    "start":    pd.NaT,
                    "end":      pd.NaT,
                    "excluded": True,
                })
        if not records:
            return pd.DataFrame(columns=["country", "name", "start", "end", "excluded"])
        return pd.DataFrame(records).sort_values("country", ascending=False)

    _rc = {"font.family": "serif", "font.serif": ["Latin Modern Roman"],
           "font.weight": "bold", "axes.titleweight": "bold",
           "axes.labelweight": "bold"}
    fp_x   = fm.FontProperties(fname=_LM_ROMAN_8_BOLD, size=11) if _LM_ROMAN_8_BOLD else None
    fp_y   = fm.FontProperties(fname=_LM_ROMAN_8_BOLD, size=13) if _LM_ROMAN_8_BOLD else None
    fp_leg = fm.FontProperties(fname=_LM_ROMAN_8_BOLD, size=14) if _LM_ROMAN_8_BOLD else None

    with plt.rc_context(_rc):
        fig, axes = plt.subplots(4, 2, figsize=(21.8, 20))
        axes = axes.flatten()

        for ax, (suffix, label) in zip(axes, VARIABLE_GROUPS):
            color = PAL_VAR.get(suffix, _OI_GREY)
            df    = _load_ranges(suffix)

            for _, row in df.iterrows():
                if pd.isna(row["start"]):
                    # No data on FRED — draw invisible bar so label appears on y-axis.
                    ax.barh(row["country"], left=pd.Timestamp("1950-01-01"),
                            width=pd.Timedelta(0), height=0.6, alpha=0)
                    continue
                c = "#cccccc" if row["excluded"] else color
                a = 0.45     if row["excluded"] else 0.9
                ax.barh(row["country"], left=row["start"],
                        width=row["end"] - row["start"],
                        height=0.6, color=c, alpha=a)

            included = df[~df["excluded"]]
            if not included.empty:
                window_start = included["start"].max()
                ax.axvspan(window_start,
                           window_start + pd.DateOffset(months=120),
                           color="grey", alpha=0.15, zorder=0)
                ax.axvline(window_start, color="#e63946", linewidth=1.2,
                           linestyle="--", zorder=5)
            ax.axvline(WINDOW_END, color="#e63946", linewidth=1.2,
                       linestyle="--", zorder=5)

            ax.set_title(label, fontsize=17)
            ax.set_xlim(pd.Timestamp("1950-01-01"), pd.Timestamp("2026-01-01"))
            ax.xaxis.set_major_locator(mdates.YearLocator(10))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.tick_params(axis="x", labelsize=11)
            ax.tick_params(axis="y", labelsize=13)
            if fp_x is not None:
                for lbl in ax.get_xticklabels():
                    lbl.set_fontproperties(fp_x)
                for lbl in ax.get_yticklabels():
                    lbl.set_fontproperties(fp_y)

        included_patch  = mpatches.Patch(color=_OI_BLUE, alpha=0.9, label="Included in analysis")
        excluded_patch  = mpatches.Patch(color="#cccccc", alpha=0.5, label="Excluded from analysis")
        window_line     = mlines.Line2D([], [], color="#e63946", linewidth=1.2,
                                        linestyle="--", label="Analysis window (start / end)")
        training_patch  = mpatches.Patch(color="grey", alpha=0.15, label="Training window (120 months)")
        fig.legend(
            handles=[included_patch, excluded_patch, window_line, training_patch],
            loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04),
            prop=fp_leg if fp_leg is not None else {"size": 14},
        )
        plt.tight_layout(rect=[0, 0.03, 1, 1])

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved data ranges plot to {save_path}")
        plt.close()


# ── internal helper ───────────────────────────────────────────────────────────
_VAR_ORDER_LIST = [
    "unemployment", "cpi", "bond_yield", "ip",
    "retail", "ppi", "consumer_confidence", "exports",
]

def _var_order(var_types) -> list[str]:
    # Return var_types sorted by the canonical PAL_VAR order.
    present = set(var_types)
    return [v for v in _VAR_ORDER_LIST if v in present]


def plot_lag_criterion_bars(combined: pd.DataFrame, save_path: str | None = None) -> None:
    """Bar chart of the mean of per-group medians for each lag selection criterion."""
    df = combined.copy()
    df["var_type"] = df["series"].str.split("_", n=1).str[1]
    agg = (
        df.groupby(["var_type", "criterion", "horizon"])["msfe_ratio"]
        .median()
        .reset_index()
    )
    means = agg.groupby("criterion")["msfe_ratio"].mean()
    criteria = ["aic", "bic", "p4", "p12"]
    labels   = ["AIC", "BIC", "p = 4", "p = 12"]
    values   = [means[c] for c in criteria]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color="#A0BCE8", width=0.5)
    ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, label="Direct = Iterated")
    ax.set_ylabel("Mean of Median MSFE Ratios", fontsize=11)
    ax.set_ylim(0.98, 1.04)
    ax.grid(False)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.001, f"{val:.4f}",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved lag criterion bar chart to {save_path}")
    plt.close()


# ── Standalone figure regeneration ────────────────────────────────────────────
# `python src/plots.py` redraws every figure from the saved results tables.
# Run main.py to recompute underlying forecasts/bootstrap results.
if __name__ == "__main__":
    PROCESSED_DIR = "data"

    combined       = pd.read_csv("results/tables/combined_final.csv")
    df_factor_boot = pd.read_csv("results/tables/factor_boot_pvalues.csv")

    plot_msfe_heatmap(
        combined, df_factor_boot=df_factor_boot,
        save_path="results/plots/msfe_heatmap.png",
    )
    plot_horizon_scatter(combined, save_path="results/plots/msfe_horizon_scatter.png")
    plot_individual_ratios(combined, save_path="results/plots/msfe_individual_ratios.png")
    plot_lag_ratio_boxplots(df_factor_boot, save_path="results/plots/msfe_lag_boxplots.png")
    plot_group_ratio_boxplots(df_factor_boot, save_path="results/plots/msfe_group_boxplots.png")
    plot_data_ranges(PROCESSED_DIR, save_path="results/plots/data_ranges.png")

    # Forecast vs actual — change these to regenerate any series/horizon/criterion.
    import joblib
    SERIES    = "germany_cpi"
    HORIZON   = 24
    CRITERION = "aic"

    raw_forecasts = joblib.load("results/cache/raw_forecasts.joblib")
    raw           = joblib.load("results/cache/raw_series.joblib")
    group_windows = joblib.load("results/cache/group_windows.joblib")
    series_dict   = joblib.load("results/cache/series_dict.joblib")

    var_type       = SERIES.split("_", 1)[1]
    g_start, g_end = group_windows[var_type]
    df_direct, df_iterated = raw_forecasts[CRITERION][SERIES][HORIZON]
    integration_order = joblib.load("results/cache/integration_order.joblib")
    plot_forecast_vs_actual(
        series_name       = SERIES,
        y                 = series_dict[SERIES],
        df_direct         = df_direct,
        df_iterated       = df_iterated,
        horizon           = HORIZON,
        criterion         = CRITERION,
        integration_order = integration_order[SERIES],
        n_train           = 120,
        dates             = raw[SERIES].loc[g_start:g_end].index,
        y_levels          = raw[SERIES].loc[g_start:g_end].values,
        save_path         = f"results/plots/forecast_vs_actual_{SERIES}_h{HORIZON}.png",
    )


def plot_group_ratio_boxplots(
    df_factor_boot: pd.DataFrame,
    save_path: str | None = None,
) -> None:
    # One box per variable group over that group's 16 median MSFE ratios
    # (4 lag rules x 4 horizons).  Groups are ordered by their mean ratio, but
    # each keeps its own PAL_VAR colour, so the hue tracks the variable and not
    # its rank.  The 16 points are overlaid because n=16 is small enough that
    # the box alone would hide the spread.

    df = df_factor_boot.copy()
    order = (
        df.groupby("var_type")["median_ratio_obs"].mean().sort_values().index.tolist()
    )
    data   = [df.loc[df["var_type"] == vt, "median_ratio_obs"].values for vt in order]
    labels = [LABEL_VAR.get(vt, vt) for vt in order]

    _rc = {"font.family": "cmr10",
           "font.weight": "normal", "axes.titleweight": "normal",
           "axes.labelweight": "normal", "mathtext.fontset": "cm",
           "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}

    with plt.rc_context(_rc):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        # Reference line first so the boxes sit on top of it.
        ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

        bp = ax.boxplot(
            data, patch_artist=True, widths=0.55, zorder=2,
            medianprops=dict(color=_DARK, linewidth=1.6),
            whiskerprops=dict(color=_DARK, linewidth=1.0),
            capprops=dict(color=_DARK, linewidth=1.0),
            flierprops=dict(marker="o", markersize=0, alpha=0),   # points drawn below
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor=_DARK, markeredgecolor="white",
                            markeredgewidth=0.8, markersize=7, zorder=5),
        )
        for patch, vt in zip(bp["boxes"], order):
            patch.set_facecolor(PAL_VAR.get(vt, _OI_GREY))
            patch.set_alpha(0.45)
            patch.set_edgecolor(_DARK)
            patch.set_linewidth(1.0)

        # Overlay the individual 16 ratios with a little horizontal jitter.
        rng = np.random.default_rng(0)
        for i, (vals, vt) in enumerate(zip(data, order), start=1):
            x = i + rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(x, vals, s=48, color=PAL_VAR.get(vt, _OI_GREY),
                       alpha=0.7, edgecolor="white", linewidth=0.6, zorder=3)

        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(labels, fontsize=17, rotation=90, va="top")
        ax.set_ylabel(r"Median MSFE Ratio $\widetilde{\mathcal{R}}_h$", fontsize=17)
        ax.tick_params(axis="y", labelsize=17)
        ax.grid(axis="y", linewidth=0.5, alpha=0.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)

        ax.set_xlim(0.4, len(order) + 0.6)

        # Legend distinguishing the box's median line from the overlaid mean marker.
        legend_handles = [
            mlines.Line2D([], [], color=_DARK, linewidth=1.6, label="Median"),
            mlines.Line2D([], [], marker="D", color="none", markerfacecolor=_DARK,
                          markeredgecolor="white", markeredgewidth=0.8, markersize=7,
                          label="Mean"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", fontsize=13, frameon=True)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"saved group ratio boxplots to {save_path}")
        plt.close()


def plot_lag_ratio_boxplots(
    df_factor_boot: pd.DataFrame,
    save_path: str | None = None,
) -> None:
    # One box per lag rule over that rule's 32 median MSFE ratios
    # (8 variable groups x 4 horizons).  Same construction as
    # plot_group_ratio_boxplots, but the lag rule is not colour-coded, so every
    # box uses the single blue of the rest of the lag-selection figures.

    df = df_factor_boot.copy()
    crit_label = {"aic": "AIC", "bic": "BIC", "p4": "AR(4)", "p12": "AR(12)"}
    order  = [c for c in ["aic", "bic", "p4", "p12"] if c in df["criterion"].unique()]
    data   = [df.loc[df["criterion"] == c, "median_ratio_obs"].values for c in order]
    labels = [crit_label.get(c, c) for c in order]

    _rc = {"font.family": "cmr10",
           "font.weight": "normal", "axes.titleweight": "normal",
           "axes.labelweight": "normal", "mathtext.fontset": "cm",
           "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}

    with plt.rc_context(_rc):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

        bp = ax.boxplot(
            data, patch_artist=True, widths=0.55, zorder=2,
            medianprops=dict(color=_DARK, linewidth=1.6),
            whiskerprops=dict(color=_DARK, linewidth=1.0),
            capprops=dict(color=_DARK, linewidth=1.0),
            flierprops=dict(marker="o", markersize=0, alpha=0),
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor=_DARK, markeredgecolor="white",
                            markeredgewidth=0.8, markersize=7, zorder=5),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(_BAR_BLUE)
            patch.set_alpha(0.45)
            patch.set_edgecolor(_DARK)
            patch.set_linewidth(1.0)

        rng = np.random.default_rng(0)
        for i, vals in enumerate(data, start=1):
            x = i + rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(x, vals, s=48, color=_BAR_BLUE,
                       alpha=0.7, edgecolor="white", linewidth=0.6, zorder=3)

        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(labels, fontsize=17, rotation=90, va="top")
        ax.set_ylabel(r"Median MSFE Ratio $\widetilde{\mathcal{R}}_h$", fontsize=17)
        ax.tick_params(axis="y", labelsize=17)
        ax.grid(axis="y", linewidth=0.5, alpha=0.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.set_xlim(0.4, len(order) + 0.6)

        # Legend distinguishing the box's median line from the overlaid mean marker.
        legend_handles = [
            mlines.Line2D([], [], color=_DARK, linewidth=1.6, label="Median"),
            mlines.Line2D([], [], marker="D", color="none", markerfacecolor=_DARK,
                          markeredgecolor="white", markeredgewidth=0.8, markersize=7,
                          label="Mean"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", fontsize=13, frameon=True)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"saved lag ratio boxplots to {save_path}")
        plt.close()
