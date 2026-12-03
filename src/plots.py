import os
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import seaborn as sns

# plot_data_ranges used to set its labels in a bold LM Roman loaded from the
# system TeX tree; it now shares the Computer Modern rc of every other figure,
# so the font lookup and its glob/font_manager imports are gone.

try:
    from src.data import EXCLUDED_SERIES, LOG_VAR_TYPES
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data import EXCLUDED_SERIES, LOG_VAR_TYPES

from statsmodels.tsa.stattools import adfuller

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


def _darken(hex_color: str, factor: float = 0.68) -> str:
    # Scale a colour's RGB channels toward black, keeping its hue.
    r, g, b = mcolors.to_rgb(hex_color)
    return mcolors.to_hex((r * factor, g * factor, b * factor))


def _lighten(hex_color: str, amount: float = 0.72) -> str:
    # Blend a colour toward white, keeping its hue; amount is the share of the
    # way to white. Used for the excluded series in plot_data_ranges, which read
    # as a faded version of their own variable group rather than as a separate
    # grey category.
    r, g, b = mcolors.to_rgb(hex_color)
    return mcolors.to_hex(tuple(ch + (1.0 - ch) * amount for ch in (r, g, b)))


# Lag rules carry their own colour family, used consistently in every figure
# that splits by lag rule. PAL_VAR already allocates all eight Okabe-Ito hues to
# the variable groups, so rather than reusing those hues at full strength (which
# would make "blue" mean bond yields in one figure and AIC in the next) the lag
# rules take four of them at a systematically lower luminance. Same palette,
# deeper shade, so the two encodings stay visually separable across the results
# section.
PAL_CRIT = {
    "aic":  _darken(_OI_BLUE),      # navy
    "bic":  _darken(_OI_VERMIL),    # brown
    "p4":   _darken(_OI_GREEN),     # deep teal
    "p12":  _darken(_OI_PURPLE),    # plum
}

LABEL_CRIT = {"aic": "AIC", "bic": "BIC", "p4": "AR(4)", "p12": "AR(12)"}

# The bivariate figures label the fixed lag orders VAR(4)/VAR(12), since the model
# they specify there is a VAR. Kept as a separate map rather than a flag so a
# figure's labels follow from which map it is handed.
LABEL_CRIT_VAR = {"aic": "AIC", "bic": "BIC", "p4": "VAR(4)", "p12": "VAR(12)"}

CRIT_ORDER = ["aic", "bic", "p4", "p12"]

# Default whisker convention in this module: the whiskers are drawn at the 10th
# and 90th percentile of each box's sample rather than at matplotlib's default
# 1.5*IQR Tukey fence. MSW summarise their own MSFE-ratio distributions by the
# 10th-90th percentile spread (their Tables 1-6), so this makes the figures
# report the same dispersion statistic the paper does instead of mixing two
# conventions. It also suits the raw pair-level VAR ratios, which are bounded
# below at zero and strongly right-skewed, a shape the symmetric Tukey fence is
# a poor fit for. Passed as `whis` to every ax.boxplot call.
_WHIS = (10, 90)

# ── On-page text sizing ───────────────────────────────────────────────────────
# thesis.tex sets A4 (21 cm) with 4 cm and 2 cm margins, so the text block is
# 15 cm wide, and every figure is included at width=\textwidth.  A figure saved
# W inches wide is therefore scaled by TEXTWIDTH_IN / W on the page, and text
# set at F points lands there at F * TEXTWIDTH_IN / W.  Matching the caption
# font means solving F = CAPTION_PT * W / TEXTWIDTH_IN, which is what
# _fit_text_to_caption below does — so the figures need no hand-tuned sizes and
# stay matched if the page geometry or a figure's dimensions change.
TEXTWIDTH_IN = (21.0 - 4.0 - 2.0) / 2.54
# \small at the document's 12pt base, i.e. the size set by the caption package.
CAPTION_PT   = 10.95
# Nominal size of the figures' primary text (axis labels and tick labels).
# Everything else keeps its ratio to this, so legends stay proportionally
# smaller rather than being flattened to a single size.
BASE_PT      = 17.0
# pad_inches used alongside bbox_inches="tight"; counted into the saved width.
_SAVE_PAD_IN = 0.05


def _figure_texts(fig) -> list:
    # Every text artist whose size should scale with the figure.
    out = list(fig.texts)
    for ax in fig.get_axes():
        out += [ax.title, ax.xaxis.label, ax.yaxis.label]
        out += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        out += list(ax.texts)
        legends = [ax.get_legend()] if ax.get_legend() is not None else []
        for leg in legends:
            out += list(leg.get_texts())
            if leg.get_title() is not None:
                out.append(leg.get_title())
    for leg in getattr(fig, "legends", []):
        out += list(leg.get_texts())
        if leg.get_title() is not None:
            out.append(leg.get_title())
    return [t for t in out if t is not None]


def _fit_text_to_caption(fig, base_pt: float = BASE_PT,
                         target_pt: float = CAPTION_PT) -> float:
    # Scale every text artist by one common factor, so that text nominally set
    # at base_pt renders at target_pt once the figure is placed at \textwidth.
    #
    # The saved width is not figsize: savefig crops to content, and the crop
    # depends on how large the text is, so the factor and the width define each
    # other.  Solved by iteration from the measured tight bbox; it settles in
    # two or three passes as long as the text is not what sets the figure width
    # (which is why the wide figures keep their legends narrower than the axes).
    texts = _figure_texts(fig)
    orig  = [t.get_fontsize() for t in texts]
    k = 1.0
    for _ in range(6):
        for t, s0 in zip(texts, orig):
            t.set_fontsize(s0 * k)
        fig.canvas.draw()
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * _SAVE_PAD_IN
        k_new = (target_pt / base_pt) * (w / TEXTWIDTH_IN)
        if abs(k_new - k) <= 0.005:
            k = k_new
            break
        k = k_new
    for t, s0 in zip(texts, orig):
        t.set_fontsize(s0 * k)
    return k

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
    crit_label = LABEL_CRIT
    crit_color = PAL_CRIT
    order = [c for c in CRIT_ORDER if c in df["criterion"].unique()]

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
    # Same box width as plot_var_horizon_boxplots, so the univariate and
    # bivariate horizon figures read as a matched pair.
    box_w   = 0.16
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
                whis=_WHIS,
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
        ax.set_ylabel(r"Median MSFE Ratio $\widetilde{\mathcal{R}}$", fontsize=17)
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
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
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
    groups: "list[str] | None" = None,
) -> None:
    # Horizontal bar chart showing data availability per country, one panel per
    # variable group.  Each group uses its Okabe-Ito colour.  Grey bars =
    # excluded from analysis.  Dashed red lines = analysis window.
    #
    # groups=None draws all eight in a 4x2 grid (the appendix overview).  Pass a
    # subset of variable-group suffixes, e.g. ["cpi"], to draw only those; the
    # grid and figure size adapt while the per-panel proportions stay identical,
    # so a one-group figure is the same panel at the same aspect ratio.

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

    if groups is not None:
        wanted = list(groups)
        unknown = [g for g in wanted if g not in dict(VARIABLE_GROUPS)]
        if unknown:
            raise ValueError(f"unknown variable group(s): {unknown}")
        VARIABLE_GROUPS = [(s, l) for s, l in VARIABLE_GROUPS if s in wanted]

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

    # Same Computer Modern face and weight as every other figure in the module,
    # so the country labels here are set in the type the boxplots use rather
    # than in a bold LM Roman of their own.
    _rc = _VAR_RC

    n_panels = len(VARIABLE_GROUPS)
    single   = n_panels == 1
    n_cols   = 2 if n_panels > 1 else 1
    n_rows   = -(-n_panels // n_cols)
    # 10.9 x 5.0 in per panel across the grid.  A lone panel is given 30% more
    # height, since its country labels are set at full size rather than shrunk
    # to grid scale and would otherwise crowd against each other.
    panel_h  = 5.0 if n_panels > 1 else 6.5

    with plt.rc_context(_rc):
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(10.9 * n_cols, panel_h * n_rows),
                                 squeeze=False)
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
                # Excluded series take a pale tint of the group's own colour
                # rather than grey, which would collide with the grey training
                # window band behind them.
                c = _lighten(color) if row["excluded"] else color
                ax.barh(row["country"], left=row["start"],
                        width=row["end"] - row["start"],
                        height=0.6, color=c, alpha=0.9)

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

            # A lone panel is set at BASE_PT like the boxplots, so that the fit
            # below lands it on the caption size. The 4x2 grid is not: eight
            # panels squeezed into one \textwidth leaves each about 3 in wide on
            # the page, and caption-size text there overruns the country labels.
            # It keeps its own smaller sizes and skips the fit accordingly.
            ax.set_title(label, fontsize=BASE_PT if single else 17)
            ax.set_xlim(pd.Timestamp("1950-01-01"), pd.Timestamp("2026-01-01"))
            ax.xaxis.set_major_locator(mdates.YearLocator(10))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.tick_params(axis="x", labelsize=BASE_PT if single else 11)
            ax.tick_params(axis="y", labelsize=BASE_PT if single else 13)

        # Blank out any grid cell left over from an odd-sized subset.
        for ax in axes[n_panels:]:
            ax.set_visible(False)

        # With one panel the legend swatch takes that group's own colour, so it
        # matches the bars beside it; across the full grid the colour varies by
        # panel and a single neutral swatch is the only honest choice.
        inc_color = (PAL_VAR.get(VARIABLE_GROUPS[0][0], _OI_BLUE)
                     if n_panels == 1 else _OI_BLUE)
        included_patch  = mpatches.Patch(color=inc_color, alpha=0.9, label="Included in analysis")
        excluded_patch  = mpatches.Patch(color=_lighten(inc_color), alpha=0.9,
                                         label="Excluded from analysis")
        window_line     = mlines.Line2D([], [], color="#e63946", linewidth=1.2,
                                        linestyle="--", label="Analysis window (start / end)")
        training_patch  = mpatches.Patch(color="grey", alpha=0.15, label="Training window (120 months)")
        # A single panel takes a two-column legend. Laid out in four columns it
        # is wider than the axes, and since savefig crops to content that would
        # make the legend, not the chart, set the figure width — the chart would
        # then not span the full text width once included at \textwidth.
        #
        # Offsets are given in inches and converted, so the gap below the axes
        # stays visually constant instead of scaling with the figure. The
        # two-column legend is twice as tall, so it needs to sit correspondingly
        # lower to clear the tick labels.
        fig_h   = panel_h * n_rows
        wide    = n_panels > 1
        reserve = (0.60 if wide else 0.15) / fig_h
        below   = (0.80 if wide else 0.85) / fig_h
        fig.legend(
            handles=[included_patch, excluded_patch, window_line, training_patch],
            loc="lower center", ncol=(4 if wide else 2),
            bbox_to_anchor=(0.5, -below),
            prop={"size": 13 if single else 14},
        )
        plt.tight_layout(rect=[0, reserve, 1, 1])

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if single:
                _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=300, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
            print(f"Saved data ranges plot to {save_path}")
        plt.close()


_VAR_ORDER_LIST = [
    "unemployment", "cpi", "bond_yield", "ip",
    "retail", "ppi", "consumer_confidence", "exports",
]


def _series_integration_order(y: "np.ndarray", log: bool, significance: float = 0.05) -> int:
    # Same rule as data.make_stationary (log candidate groups, then ADF up to
    # twice), applied here to each series' own full raw history rather than a
    # common cross-country window -- this heatmap covers excluded series too,
    # which were never run through the group-window step main.py applies
    # before make_stationary. A handful of the "level" groups' non-Western
    # codes are already growth rates (e.g. latvia_ip, lithuania_ip can go
    # negative), so the log step is skipped for any series it would make
    # non-finite rather than forcing it and crashing the ADF test.
    y = np.asarray(y, dtype=float)
    if log and np.all(y > 0):
        y = np.log(y)
    d = 0
    while d < 2 and adfuller(y, autolag="AIC")[1] >= significance:
        y = np.diff(y)
        d += 1
    return d


def plot_data_availability_heatmap(data_dir: str = "data", save_path: str | None = None) -> None:
    # Overview heatmap of every country x variable-group combination (17
    # countries x 8 groups = 136 possible series, 132 of which exist on
    # FRED). Two colours only, so the cell colour carries one meaning:
    # _BAR_BLUE (the same blue plot_msfe_heatmap uses) = included in the
    # analysis, grey = in EXCLUDED_SERIES, and the four combinations FRED
    # has no series for at all are left plain white. Each present cell
    # states the series' integration order I(d) and the date of its first
    # observation, so the figure doubles as the appendix's
    # data-availability reference.
    data_dir = Path(data_dir)

    records: dict[tuple[str, str], dict] = {}
    countries: set[str] = set()
    for f in sorted(data_dir.glob("*.csv")):
        name = f.stem
        for vg in _VAR_ORDER_LIST:
            suffix = f"_{vg}"
            if name.endswith(suffix):
                country = name[: -len(suffix)]
                break
        else:
            continue  # not one of the eight known variable groups
        countries.add(country)
        df = pd.read_csv(f, parse_dates=["observation_date"])
        y = df[df.columns[1]].to_numpy(dtype=float)
        records[(country, vg)] = {
            "name":     name,
            "order":    _series_integration_order(y, vg in LOG_VAR_TYPES),
            "start":    df["observation_date"].min(),
            "excluded": name in EXCLUDED_SERIES,
        }

    countries = sorted(countries)
    n_rows, n_cols = len(countries), len(_VAR_ORDER_LIST)

    # Missing combinations stay plain white and carry no annotation; the
    # legend names them, and an empty cell already reads as absent. They are
    # tracked separately only to skip their annotation -- nothing is drawn
    # for them at all, so the two vertically adjacent pairs (Latvia and
    # Lithuania, in PPI and in Exports) merge into one white block, which is
    # the honest reading: neither country has either series.
    # Excluded cells take a pale tint of the same blue used for included
    # cells (the convention plot_data_ranges also uses for its excluded
    # bars), rather than a neutral grey -- that grey read as a third,
    # unrelated colour category next to the blue/white scheme instead of a
    # faded version of "included".
    _EXCLUDED_COLOR = _lighten(_BAR_BLUE)

    rgb     = np.ones((n_rows, n_cols, 3))
    annot   = np.full((n_rows, n_cols), "", dtype=object)
    missing = np.zeros((n_rows, n_cols), dtype=bool)
    for i, country in enumerate(countries):
        for j, vg in enumerate(_VAR_ORDER_LIST):
            rec = records.get((country, vg))
            if rec is None:
                missing[i, j] = True
                continue
            rgb[i, j] = mcolors.to_rgb(_EXCLUDED_COLOR if rec["excluded"] else _BAR_BLUE)
            annot[i, j] = f"I({rec['order']})\n{rec['start']:%Y-%m}"

    _rc = _VAR_RC
    with plt.rc_context(_rc):
        # Cells are not forced square; the figure is sized so the saved image
        # comes out at roughly the same aspect ratio as msfe_heatmap.png, so
        # the two heatmaps sit at a comparable size on the page.
        fig, ax = plt.subplots(figsize=(9.6, 12.4))
        ax.imshow(rgb, aspect="auto", interpolation="none")

        # Column/row labels are this figure's primary text (there is no title
        # or axis label competing for that role), so they are authored at
        # BASE_PT like the single-panel figures' titles and left for
        # _fit_text_to_caption below to bring down to caption size once the
        # figure is placed at \textwidth. Cell annotations and the legend are
        # set proportionally smaller, at the same ratio to BASE_PT that they
        # previously held to the old 13pt label size, so the fit rescales the
        # whole figure without changing its internal balance.
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([LABEL_VAR[vg] for vg in _VAR_ORDER_LIST],
                            fontsize=BASE_PT, rotation=25, ha="left")
        ax.xaxis.tick_top()
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([c.replace("_", " ").title() for c in countries], fontsize=BASE_PT)
        # length=0 drops the tick marks themselves -- with tick_top() moving
        # the column labels above the grid, those marks read as a second,
        # redundant grid sitting above the heatmap proper.
        ax.tick_params(which="major", bottom=False, left=False, top=False, length=0)

        for i in range(n_rows):
            for j in range(n_cols):
                if missing[i, j]:
                    continue
                ax.text(j, i, annot[i, j], ha="center", va="center",
                        fontsize=8.5 / 13 * BASE_PT * 1.1, color=_DARK, linespacing=1.6)

        # sns.set_theme(style="whitegrid") is applied module-wide, so the axes
        # arrive with a major grid enabled at the tick positions -- i.e. down
        # the middle of every cell, drawn over the image. Off explicitly (as
        # plot_msfe_heatmap does) before turning on the minor grid, which is
        # the one that belongs here: it falls between cells, not through them.
        ax.grid(False, which="major")
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.0)
        ax.tick_params(which="minor", bottom=False, left=False, top=False, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        included_patch = mpatches.Patch(facecolor=_BAR_BLUE, label="Included in analysis")
        excluded_patch = mpatches.Patch(facecolor=_EXCLUDED_COLOR, label="Excluded from analysis")
        # The swatch keeps a hairline edge the cells themselves no longer have,
        # since a white patch on a white legend is otherwise invisible.
        missing_patch  = mpatches.Patch(facecolor="white", edgecolor="#bbbbbb",
                                        linewidth=0.8, label="No series available")
        # ax.legend (not fig.legend) so bbox_to_anchor is in axes fraction and
        # the legend sits right under the grid regardless of how much room
        # tight_layout reserves above the axes for the rotated column labels
        # -- with a fig-level legend that margin left a large blank gap once
        # the square-cell figure became tall and narrow.
        ax.legend(handles=[included_patch, excluded_patch, missing_patch],
                  loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02),
                  frameon=False, fontsize=12 / 13 * BASE_PT)

        plt.tight_layout()
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # Rescale every text artist so the column/row labels (this
            # figure's primary text, set to BASE_PT above) land at the
            # caption's own size once the figure is placed at \textwidth in
            # the thesis -- same convention plot_data_ranges uses for its
            # single-panel figure.
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=_SAVE_PAD_IN)
            print(f"Saved data availability heatmap to {save_path}")
        plt.close()


# ── internal helper ───────────────────────────────────────────────────────────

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
            data, patch_artist=True, widths=0.55, zorder=2, whis=_WHIS,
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
        ax.set_ylabel(r"Median MSFE Ratio $\widetilde{\mathcal{R}}$", fontsize=17)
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
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
            print(f"saved group ratio boxplots to {save_path}")
        plt.close()


def plot_lag_ratio_boxplots(
    df_factor_boot: pd.DataFrame,
    save_path: str | None = None,
) -> None:
    # One box per lag rule over that rule's 32 median MSFE ratios
    # (8 variable groups x 4 horizons).  Same construction as
    # plot_group_ratio_boxplots, with each box carrying its lag rule's PAL_CRIT
    # colour so the lag-rule encoding is identical across every figure.

    df = df_factor_boot.copy()
    order  = [c for c in CRIT_ORDER if c in df["criterion"].unique()]
    data   = [df.loc[df["criterion"] == c, "median_ratio_obs"].values for c in order]
    labels = [LABEL_CRIT.get(c, c) for c in order]

    _rc = {"font.family": "cmr10",
           "font.weight": "normal", "axes.titleweight": "normal",
           "axes.labelweight": "normal", "mathtext.fontset": "cm",
           "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}

    with plt.rc_context(_rc):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

        bp = ax.boxplot(
            data, patch_artist=True, widths=0.55, zorder=2, whis=_WHIS,
            medianprops=dict(color=_DARK, linewidth=1.6),
            whiskerprops=dict(color=_DARK, linewidth=1.0),
            capprops=dict(color=_DARK, linewidth=1.0),
            flierprops=dict(marker="o", markersize=0, alpha=0),
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor=_DARK, markeredgecolor="white",
                            markeredgewidth=0.8, markersize=7, zorder=5),
        )
        for patch, c in zip(bp["boxes"], order):
            patch.set_facecolor(PAL_CRIT.get(c, _OI_GREY))
            patch.set_alpha(0.45)
            patch.set_edgecolor(_DARK)
            patch.set_linewidth(1.0)

        rng = np.random.default_rng(0)
        for i, (vals, c) in enumerate(zip(data, order), start=1):
            x = i + rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(x, vals, s=48, color=PAL_CRIT.get(c, _OI_GREY),
                       alpha=0.7, edgecolor="white", linewidth=0.6, zorder=3)

        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(labels, fontsize=17, rotation=90, va="top")
        ax.set_ylabel(r"Median MSFE Ratio $\widetilde{\mathcal{R}}$", fontsize=17)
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
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
            print(f"saved lag ratio boxplots to {save_path}")
        plt.close()


# The raw pair-level ratios have a long right tail (max ~36 for the VAR panel)
# driven by a handful of near-zero iterated-MSFE cases. Every raw-ratio figure
# below hides fliers and clips the axis to the whisker range, matching the
# convention already used in the univariate boxplots. Nothing is dropped from
# any computed statistic — the box, whiskers, median and mean are all built
# from the full sample; only the drawing is bounded.


def _whisker_limits(
    data: list[np.ndarray],
    pad: float = 0.04,
    pad_top: float | None = None,
) -> tuple[float, float] | None:
    # Tightest y-window that still shows every box's whisker caps in full.
    # Whiskers are drawn at the _WHIS percentiles, so taking the same
    # percentiles here reproduces the bounds the boxplot itself will draw
    # rather than guessing a fixed window. Keep this in step with _WHIS.
    # pad_top can be raised above pad to leave room for an in-axes legend.
    if pad_top is None:
        pad_top = pad
    lo_vals, hi_vals = [], []
    for x in data:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        lo_q, hi_q = np.percentile(x, _WHIS)
        lo_vals.append(lo_q)
        hi_vals.append(hi_q)
    if not lo_vals:
        return None
    lo, hi = min(lo_vals), max(hi_vals)
    span = hi - lo
    return lo - pad * span, hi + pad_top * span

# Per-box style shared by both VAR figures: dark median line, diamond mean
# marker, no per-point overlay. Each box here summarises thousands of raw
# pair-level ratios (vs. n=8/16/32 group medians in the univariate figures), so
# individual points would be an opaque smear rather than an informative overlay.
_VAR_BOX_KW = dict(
    patch_artist=True,
    whis=_WHIS,
    medianprops=dict(color=_DARK, linewidth=1.6),
    whiskerprops=dict(color=_DARK, linewidth=1.0),
    capprops=dict(color=_DARK, linewidth=1.0),
    flierprops=dict(marker="o", markersize=0, alpha=0),
    showmeans=True,
    meanprops=dict(marker="D", markerfacecolor=_DARK, markeredgecolor="white",
                    markeredgewidth=0.8, markersize=7, zorder=5),
)

_VAR_RC = {"font.family": "cmr10",
           "font.weight": "normal", "axes.titleweight": "normal",
           "axes.labelweight": "normal", "mathtext.fontset": "cm",
           "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}


def _crit_legend_handles(order: list[str], mean_label: str = "Mean",
                        labels: dict | None = None) -> list:
    # Lag-rule swatches plus the median/mean key, in the shared PAL_CRIT colours.
    labels = LABEL_CRIT if labels is None else labels
    handles = [mpatches.Patch(facecolor=PAL_CRIT.get(c, _OI_GREY), alpha=0.45,
                              edgecolor=_DARK, linewidth=1.0,
                              label=labels.get(c, c))
               for c in order]
    handles.append(mlines.Line2D([], [], color=_DARK, linewidth=1.6, label="Median"))
    handles.append(mlines.Line2D([], [], marker="D", color="none", markerfacecolor=_DARK,
                                 markeredgecolor="white", markeredgewidth=0.8,
                                 markersize=7, label=mean_label))
    return handles


def plot_var_horizon_boxplots(
    combined_var: pd.DataFrame,
    save_path: str | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    # Raw pairwise VAR MSFE ratios by horizon, split by lag rule: 4 lag rules x
    # 4 horizons = 16 boxes, each over 2000 pairs x 2 targets = 4000 ratios.
    # Same dodged-by-lag-rule construction and PAL_CRIT colours as the
    # univariate horizon figure (plot_horizon_scatter), so the two read as a
    # matched pair. ylim defaults to the whisker range across all boxes.

    df = combined_var.copy()
    order    = [c for c in CRIT_ORDER if c in df["criterion"].unique()]
    horizons = sorted(df["horizon"].unique())

    # Evenly spaced categorical slots for the horizons, so the four dodged boxes
    # per horizon stay legible regardless of the unequal 3/6/12/24 spacing.
    n_crit  = len(order)
    box_w   = 0.16
    offsets = (np.arange(n_crit) - (n_crit - 1) / 2) * (box_w * 1.15)

    all_data = [df.loc[(df["criterion"] == c) & (df["horizon"] == h), "msfe_ratio"].values
                for c in order for h in horizons]
    if ylim is None:
        ylim = _whisker_limits(all_data)

    # Overall mean across all four lag rules at each horizon, matching the
    # black dashed line in the univariate horizon figure. Computed on the full
    # sample, so the long right tail lifts it above the per-box medians.
    overall = df.groupby("horizon")["msfe_ratio"].mean().reindex(horizons)

    with plt.rc_context(_VAR_RC):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

        for ci, c in enumerate(order):
            color = PAL_CRIT.get(c, _OI_GREY)
            data, positions = [], []
            for hi, h in enumerate(horizons):
                data.append(df.loc[(df["criterion"] == c) & (df["horizon"] == h),
                                   "msfe_ratio"].values)
                positions.append(hi + offsets[ci])

            bp = ax.boxplot(data, positions=positions, widths=box_w, zorder=2,
                            **_VAR_BOX_KW)
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.45)
                patch.set_edgecolor(_DARK)
                patch.set_linewidth(1.0)

        # Overall mean across all four lag rules, tracked across horizons.
        ax.plot(range(len(horizons)), overall.values, color="black",
                linestyle="--", linewidth=1.8, alpha=0.35, zorder=3)
        ax.scatter(range(len(horizons)), overall.values, color="black",
                   s=48, edgecolor="white", linewidth=0.6, zorder=4)

        ax.set_xticks(range(len(horizons)))
        ax.set_xticklabels([str(h) for h in horizons], fontsize=17)
        ax.set_xlim(-0.6, len(horizons) - 0.4)
        ax.set_xlabel("Horizon (months)", fontsize=17)
        ax.set_ylabel(r"MSFE Ratio $\mathcal{R}$", fontsize=17)
        ax.tick_params(axis="y", labelsize=17)
        ax.grid(axis="y", linewidth=0.5, alpha=0.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        if ylim is not None:
            ax.set_ylim(*ylim)

        handles = _crit_legend_handles(order, mean_label="Mean (per box)",
                                      labels=LABEL_CRIT_VAR)
        handles.append(mlines.Line2D([], [], linestyle="none", marker="o",
                                     markersize=9, markerfacecolor="black",
                                     markeredgecolor="white", label="Overall mean"))
        ax.legend(handles=handles, fontsize=14, framealpha=0.9,
                  loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
                  frameon=True, handletextpad=0.5, columnspacing=1.4)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
            print(f"saved VAR horizon boxplots to {save_path}")
        plt.close()


def plot_var_lag_boxplots(
    combined_var: pd.DataFrame,
    save_path: str | None = None,
    ylim: tuple[float, float] | None = None,
    ylabel: str = r"MSFE Ratio $\mathcal{R}$",
    log_label: str = "VAR lag ratio boxplots",
    labels: dict | None = None,
) -> None:
    # One box per lag rule over ALL raw MSFE ratios under that rule, in the
    # shared PAL_CRIT lag-rule colours. For the VAR panel that is 2000 pairs x
    # 2 targets x 4 horizons = 16,000 ratios per box; the same function serves
    # the univariate per-series table (scripts/ar_msfe_boxplot.py), which has
    # the same criterion/msfe_ratio columns. ylim defaults to the whisker range.

    df = combined_var.copy()
    order  = [c for c in CRIT_ORDER if c in df["criterion"].unique()]
    data   = [df.loc[df["criterion"] == c, "msfe_ratio"].values for c in order]
    crit_labels = LABEL_CRIT if labels is None else labels
    labels = [crit_labels.get(c, c) for c in order]

    if ylim is None:
        # Extra headroom on top so the in-axes legend cannot cover a whisker cap.
        ylim = _whisker_limits(data, pad_top=0.20)

    with plt.rc_context(_VAR_RC):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        ax.axhline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

        bp = ax.boxplot(data, widths=0.55, zorder=2, **_VAR_BOX_KW)
        for patch, c in zip(bp["boxes"], order):
            patch.set_facecolor(PAL_CRIT.get(c, _OI_GREY))
            patch.set_alpha(0.45)
            patch.set_edgecolor(_DARK)
            patch.set_linewidth(1.0)

        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=17)
        ax.set_xlim(0.4, len(labels) + 0.6)
        ax.set_ylabel(ylabel, fontsize=17)
        ax.tick_params(axis="y", labelsize=17)
        ax.grid(axis="y", linewidth=0.5, alpha=0.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        if ylim is not None:
            ax.set_ylim(*ylim)

        legend_handles = [
            mlines.Line2D([], [], color=_DARK, linewidth=1.6, label="Median"),
            mlines.Line2D([], [], marker="D", color="none", markerfacecolor=_DARK,
                          markeredgecolor="white", markeredgewidth=0.8, markersize=7,
                          label="Mean"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", fontsize=13, frameon=True)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
            print(f"saved {log_label} to {save_path}")
        plt.close()


# ── Standalone figure regeneration ────────────────────────────────────────────
# `python src/plots.py` redraws every figure from the saved results tables.
# Run main.py to recompute underlying forecasts/bootstrap results.
if __name__ == "__main__":
    PROCESSED_DIR = "data"

    combined       = pd.read_csv("results/tables/combined_final.csv")
    df_factor_boot = pd.read_csv("results/tables/factor_boot_pvalues.csv")
    combined_var   = pd.read_csv("results/tables/combined_final_var.csv")

    plot_msfe_heatmap(
        combined, df_factor_boot=df_factor_boot,
        save_path="results/plots/msfe_heatmap.png",
    )
    plot_horizon_scatter(combined, save_path="results/plots/msfe_horizon_scatter.png")
    plot_individual_ratios(combined, save_path="results/plots/msfe_individual_ratios.png")
    plot_lag_ratio_boxplots(df_factor_boot, save_path="results/plots/msfe_lag_boxplots.png")
    plot_group_ratio_boxplots(df_factor_boot, save_path="results/plots/msfe_group_boxplots.png")
    plot_data_ranges(PROCESSED_DIR, save_path="results/plots/data_ranges.png")
    # CPI-only cut used as the worked example in the appendix; the full grid
    # above is kept for reference but is no longer included in the thesis.
    plot_data_ranges(PROCESSED_DIR, save_path="results/plots/data_ranges_cpi.png",
                     groups=["cpi"])
    plot_data_availability_heatmap(
        PROCESSED_DIR, save_path="results/plots/data_availability_heatmap.png")

    # Bivariate VAR figures — same two thesis figures, drawn from the pair table.
    plot_var_lag_boxplots(combined_var,
                          save_path="results/plots/var_lag_boxplots.png",
                          labels=LABEL_CRIT_VAR)
    plot_var_horizon_boxplots(combined_var,
                              save_path="results/plots/var_horizon_boxplots.png")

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


# -- Absolute performance: the eight forecasting methods against one benchmark -
# Every other MSFE figure in this module draws R = MSFE(direct)/MSFE(iterated),
# a within-lag-rule comparison that says nothing about which specification
# forecasts best overall. This figure answers that second question by putting
# all eight methods (2 models x 4 lag rules) on one scale-free axis, following
# the construction of MSW's Tables 3 and 6 but taking the ITERATED AIC forecast
# as the benchmark, so the reference point is the specification MSW single out.
# Raw MSFEs are in the squared units of their series and cannot be pooled, hence
# the ratio to a common benchmark computed within each series and horizon.


def _relative_msfe_points(
    combined: pd.DataFrame,
    bench_model: str = "iterated",
    bench_crit: str = "aic",
) -> pd.DataFrame:
    # One relative MSFE per (horizon, model, lag rule), aggregated in the two
    # stages used throughout the univariate results: median across the series of
    # a variable group, then mean across the eight groups. Aggregating in one
    # step would let the groups with the most countries dominate, which is the
    # same reason plot_lag_ratio_boxplots summarises group medians rather than
    # raw per-series ratios.
    df = combined.copy()
    long = df.melt(
        id_vars=["series", "horizon", "criterion"],
        value_vars=["msfe_iterated", "msfe_direct"],
        var_name="model", value_name="msfe",
    )
    long["model"] = long["model"].str.replace("msfe_", "", regex=False)

    bench = (long.loc[(long["model"] == bench_model)
                      & (long["criterion"] == bench_crit),
                      ["series", "horizon", "msfe"]]
                 .rename(columns={"msfe": "bench"}))
    long = long.merge(bench, on=["series", "horizon"], how="inner")
    long["rel"] = long["msfe"] / long["bench"]

    long["group"] = long["series"].str.split("_", n=1).str[1]
    cell = (long.groupby(["group", "horizon", "model", "criterion"])["rel"]
                .median().reset_index())
    return (cell.groupby(["horizon", "model", "criterion"])["rel"]
                .mean().reset_index())


def _relative_msfe_points_var(
    combined_var: pd.DataFrame,
    bench_model: str = "iterated",
    bench_crit: str = "aic",
) -> pd.DataFrame:
    # Bivariate counterpart of _relative_msfe_points. The pairs cross variable
    # groups, so the cell structure of the univariate results has no counterpart
    # here and the ratios are summarised in one stage: the median across the
    # 4000 pair-targets at each horizon. The median rather than the mean, for
    # the same right-skew reason the bivariate ratios are summarised that way
    # throughout Section 4.2.
    df = combined_var.copy()
    long = df.melt(
        id_vars=["pair", "target_index", "horizon", "criterion"],
        value_vars=["msfe_iterated", "msfe_direct"],
        var_name="model", value_name="msfe",
    )
    long["model"] = long["model"].str.replace("msfe_", "", regex=False)

    bench = (long.loc[(long["model"] == bench_model)
                      & (long["criterion"] == bench_crit),
                      ["pair", "target_index", "horizon", "msfe"]]
                 .rename(columns={"msfe": "bench"}))
    long = long.merge(bench, on=["pair", "target_index", "horizon"], how="inner")
    long["rel"] = long["msfe"] / long["bench"]

    return (long.groupby(["horizon", "model", "criterion"])["rel"]
                .median().reset_index())


def plot_absolute_msfe_dumbbell(
    combined: pd.DataFrame,
    save_path: str | None = None,
    bench_model: str = "iterated",
    bench_crit: str = "aic",
    design: str = "univariate",
) -> None:
    # One panel per horizon, one row per lag rule, two markers per row: the
    # iterated forecast (filled) and the direct forecast (open), joined by a
    # segment whose length is that lag rule's iterated-over-direct advantage.
    # Lag rules keep their PAL_CRIT colour, so the encoding matches every other
    # figure that splits by lag rule; the model is carried by marker fill alone,
    # which adds a second dimension without spending a second colour family.
    points = (_relative_msfe_points_var if design == "bivariate"
              else _relative_msfe_points)
    pts = points(combined, bench_model, bench_crit)

    order    = [c for c in CRIT_ORDER if c in pts["criterion"].unique()]
    horizons = sorted(pts["horizon"].unique())
    ypos     = {c: i for i, c in enumerate(order)}

    with plt.rc_context(_VAR_RC):
        fig, axes = plt.subplots(
            1, len(horizons), figsize=(13, 4.2), sharex=True, sharey=True,
        )
        axes = np.atleast_1d(axes)

        for ax, h in zip(axes, horizons):
            sub = pts[pts["horizon"] == h]
            ax.axvline(1.0, linestyle="--", color=_DARK, linewidth=1, zorder=1)

            for c in order:
                row = sub[sub["criterion"] == c]
                x_it = row.loc[row["model"] == "iterated", "rel"]
                x_di = row.loc[row["model"] == "direct",   "rel"]
                if x_it.empty or x_di.empty:
                    continue
                x_it, x_di = float(x_it.iloc[0]), float(x_di.iloc[0])
                y = ypos[c]

                ax.plot([x_it, x_di], [y, y], color=PAL_CRIT.get(c, _OI_GREY),
                        linewidth=2.2, alpha=0.75, solid_capstyle="round",
                        zorder=2)
                # Iterated: filled. Drawn through seaborn so the marker sizing
                # and the module's theme stay in step with the other figures.
                sns.scatterplot(x=[x_it], y=[y], ax=ax, legend=False,
                                marker="o", s=150, zorder=4,
                                facecolor=PAL_CRIT.get(c, _OI_GREY),
                                edgecolor="white", linewidth=0.9)
                # Direct: open, same hue on the edge.
                sns.scatterplot(x=[x_di], y=[y], ax=ax, legend=False,
                                marker="o", s=150, zorder=3,
                                facecolor="white",
                                edgecolor=PAL_CRIT.get(c, _OI_GREY),
                                linewidth=2.0)

            ax.set_title(rf"$h={h}$", fontsize=17)
            ax.set_ylim(len(order) - 0.5, -0.5)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.grid(axis="x", linewidth=0.5, alpha=0.5)
            ax.grid(axis="y", visible=False)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=17)
            ax.margins(x=0.10)

        axes[0].set_yticks(range(len(order)))
        crit_labels = LABEL_CRIT_VAR if design == "bivariate" else LABEL_CRIT
        axes[0].set_yticklabels([crit_labels.get(c, c) for c in order],
                                fontsize=17)
        bench_label = (f"{bench_model.capitalize()} "
                       f"{crit_labels.get(bench_crit, bench_crit)}")
        fig.supxlabel(f"MSFE relative to the {bench_label} forecast",
                      fontsize=17, y=0.10)

        handles = [
            mlines.Line2D([], [], marker="o", linestyle="none", markersize=11,
                          markerfacecolor=_DARK, markeredgecolor="white",
                          markeredgewidth=0.9, label="Iterated"),
            mlines.Line2D([], [], marker="o", linestyle="none", markersize=11,
                          markerfacecolor="white", markeredgecolor=_DARK,
                          markeredgewidth=2.0, label="Direct"),
            mlines.Line2D([], [], linestyle="--", color=_DARK, linewidth=1,
                          label=bench_label),
        ]
        # Figure-level legend below the x label: an in-axes legend would sit on
        # top of the AR(12) and AR(4) markers in the h=24 panel, which carry the
        # widest spread and are the ones the reader is there to see.
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=13,
                   frameon=True, bbox_to_anchor=(0.5, -0.02))

        fig.subplots_adjust(bottom=0.30, wspace=0.08)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            _fit_text_to_caption(fig)
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        pad_inches=_SAVE_PAD_IN)
            print(f"saved absolute MSFE dumbbell plot to {save_path}")
        plt.close()
