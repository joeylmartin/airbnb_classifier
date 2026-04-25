import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from globals import Col, ColType
# `df` and the processing helpers are imported inside __main__ AFTER the
# --city chdir, so ingest reads listings.csv from the right folder.


# ── 2D KDE plot ───────────────────────────────────────────────────────────────

def plot_kde2d(x, y, bandwidth, x_label, y_label, title,
               ax, cmap="magma", n_grid=300,
               x_tick_labels=None, scatter_alpha=0.08, scatter_size=4):
    """
    Draw a filled-contour 2D Gaussian KDE with an optional scatter overlay.

    Parameters
    ----------
    x, y            : paired numeric arrays (encode categoricals before passing)
    bandwidth       : KDE bandwidth (see kde2d docstring)
    x_label/y_label : axis labels
    title           : subplot title
    ax              : matplotlib Axes to draw on
    cmap            : colormap for the density fill
    n_grid          : grid resolution
    x_tick_labels   : dict {numeric_value: label_string} to relabel x-axis ticks
    scatter_alpha   : opacity of the raw-data scatter overlay (0 = off)
    scatter_size    : size of scatter dots
    """
    Xi, Yi, zi = kde2d(x, y, bandwidth=bandwidth, n_grid=n_grid)

    cf = ax.contourf(Xi, Yi, zi, levels=20, cmap=cmap)
    ax.contour(Xi, Yi, zi, levels=10, colors="white", linewidths=0.4, alpha=0.4)
    plt.colorbar(cf, ax=ax, label="density")

    if scatter_alpha > 0:
        ax.scatter(x, y, s=scatter_size, alpha=scatter_alpha,
                   color="white", linewidths=0)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)

    if x_tick_labels:
        ticks = sorted(x_tick_labels)
        ax.set_xticks(ticks)
        ax.set_xticklabels([x_tick_labels[t] for t in ticks],
                           rotation=20, ha="right")


def plot_kde_rows(df, row_x: Col, row_y: Col, bandwidth=0.25,
                  cap_quantile: float = None, cmap="magma",
                  scatter_alpha=0.06, scatter_size=5):
    """
    KDE density plot for any two Col columns.

    Parameters
    ----------
    df            : source dataframe
    row_x, row_y  : Col enum members selecting the x and y columns
    bandwidth     : KDE bandwidth
    cap_quantile  : if set (e.g. 0.98), caps the y column at that quantile
                    to reduce outlier dominance
    cmap          : colormap
    scatter_alpha : scatter overlay opacity
    scatter_size  : scatter dot size
    """
    plot_data = df[[row_x.key, row_y.key]].dropna().copy()

    if cap_quantile is not None:
        cap = plot_data[row_y.key].quantile(cap_quantile)
        plot_data = plot_data[plot_data[row_y.key] <= cap]

    _, ax = plt.subplots(figsize=(10, 7))

    plot_kde2d(
        x=plot_data[row_x.key],
        y=plot_data[row_y.key],
        bandwidth=bandwidth,
        x_label=row_x.label,
        y_label=row_y.label,
        title=f"Joint density: {row_y.label} vs {row_x.label}  (bandwidth={bandwidth})",
        ax=ax,
        cmap=cmap,
        scatter_alpha=scatter_alpha,
        scatter_size=scatter_size,
    )

    filename = f"kde_{row_y.key}_vs_{row_x.key}.png"
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\nPlot saved to {filename}")


def plot_listings_vs_response_rate(df, bandwidth=0.25):
    """Preserved: KDE of calculated_host_listings_count vs host_response_rate."""
    plot_kde_rows(
        df,
        row_x=Col.HOST_RESPONSE_RATE,
        row_y=Col.CALCULATED_HOST_LISTINGS_COUNT,
        bandwidth=bandwidth,
        cap_quantile=0.98,
    )


# ── Correlation matrices ──────────────────────────────────────────────────────

def plot_correlation_matrices(cols=None, save_path="correlation_matrices.png",
                               methods=("pearson", "kendall", "spearman")):
    """
    Plot and save Pearson / Kendall / Spearman correlation matrices.

    Parameters
    ----------
    cols      : list of Col members to include (defaults to get_corr_cols())
    save_path : file path for the saved PNG
    methods   : correlation methods to display
    """
    cols = cols or get_corr_cols()
    numeric_df = build_corr_df(cols)
    labels = [c.label for c in cols]
    n = len(cols)

    fig, axes = plt.subplots(1, len(methods), figsize=(14 * len(methods), 12))
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        corr = numeric_df.corr(method=method)

        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("r", fontsize=10)

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)

        for i in range(n):
            for j in range(n):
                val = corr.values[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=5, color="black" if abs(val) < 0.7 else "white")

        ax.set_title(f"{method.capitalize()} correlation", fontsize=13, pad=10)

    fig.suptitle("Correlation matrices", fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\nCorrelation matrices saved to {save_path}")


# ── Feature distribution browser ─────────────────────────────────────────────

def browse_distributions(cols=None, cap_quantile=0.99):
    """
    Paginated distribution viewer — press ← / → (or A / D) to step through features.

    For each feature shows a histogram + KDE with mean and median marked.

    Parameters
    ----------
    cols         : list of Col members to browse (defaults to get_corr_cols())
    cap_quantile : upper quantile cap applied to numeric columns to reduce
                   outlier distortion (set to None to disable)
    """
    cols = cols or get_corr_cols()
    idx = [0]  # mutable so the closure can update it

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(bottom=0.15)

    def draw(i):
        ax.clear()
        col = cols[i]
        series = df[col.key].dropna()

        if col.col_type == ColType.BOOLEAN:
            counts = series.map({True: "True", False: "False"}).value_counts()
            ax.bar(counts.index, counts.values, color=["#4c8fd6", "#d65c4c"])
            ax.set_ylabel("Count")
        else:
            series = pd.to_numeric(series, errors="coerce").dropna()
            if cap_quantile is not None and len(series):
                cap = series.quantile(cap_quantile)
                series = series[series <= cap]

            mean_val   = series.mean()
            median_val = series.median()

            ax.hist(series, bins=60, density=True, alpha=0.4,
                    color="#4c8fd6", label="histogram")

            try:
                kde = gaussian_kde(series, bw_method="scott")
                xs  = np.linspace(series.min(), series.max(), 400)
                ax.plot(xs, kde(xs), color="#1a5fa8", linewidth=2, label="KDE")
            except Exception:
                pass

            ax.axvline(mean_val,   color="#e05c00", linewidth=1.5,
                       linestyle="--", label=f"mean {mean_val:.2f}")
            ax.axvline(median_val, color="#009966", linewidth=1.5,
                       linestyle=":",  label=f"median {median_val:.2f}")
            ax.legend(fontsize=9)
            ax.set_xlabel(col.label)
            ax.set_ylabel("Density")

        ax.set_title(f"{col.label}  [{i + 1}/{len(cols)}]", fontsize=13)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("right", "d"):
            idx[0] = (idx[0] + 1) % len(cols)
        elif event.key in ("left", "a"):
            idx[0] = (idx[0] - 1) % len(cols)
        else:
            return
        draw(idx[0])

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.text(0.5, 0.02, "← / → or A / D  to navigate", ha="center",
             fontsize=9, color="grey")

    draw(0)
    plt.show()


# ── Interactive commercial score explorer ─────────────────────────────────────

def browse_commercial_score():
    """
    Distribution of commercial_score with live weight sliders.

    Sliders control W_ROOM_TYPE, W_HOST_LISTINGS, W_AVAILABILITY, W_OCCUPANCY.
    The histogram + KDE updates in real time as you drag.
    """
    from matplotlib.widgets import Slider

    mask_room  = df[Col.ROOM_TYPE.key].isin(["Entire home/apt", "Hotel room"])
    listings_raw = pd.to_numeric(df[Col.HOST_TOTAL_LISTINGS_COUNT.key], errors="coerce")

    avail_raw  = pd.to_numeric(df[Col.AVAILABILITY_365.key], errors="coerce")
    avail_vals = avail_raw.where(avail_raw > 0, 0.0).fillna(0.0)

    occ_raw = pd.to_numeric(df[Col.ESTIMATED_OCCUPANCY_L365D.key], errors="coerce")

    def compute_scores(w_room, w_listings, w_avail, w_occ):
        return (
              mask_room.astype(float)      * w_room
            + listings_raw.fillna(0)       * w_listings
            + avail_vals                   * w_avail
            + occ_raw.fillna(0)            * w_occ
        )

    init = dict(room=0.9939, listings=0.0308, avail=0.1063, occ=0.0019)

    fig, ax_hist = plt.subplots(figsize=(11, 7))
    plt.subplots_adjust(left=0.1, bottom=0.38)

    ax_s_room     = fig.add_axes([0.15, 0.26, 0.70, 0.03])
    ax_s_listings = fig.add_axes([0.15, 0.20, 0.70, 0.03])
    ax_s_avail    = fig.add_axes([0.15, 0.14, 0.70, 0.03])
    ax_s_occ      = fig.add_axes([0.15, 0.08, 0.70, 0.03])

    s_room     = Slider(ax_s_room,     "W room type",     0, 2, valinit=init["room"],     valstep=0.0001, valfmt="%.4f")
    s_listings = Slider(ax_s_listings, "W host listings", 0, 2, valinit=init["listings"], valstep=0.0001, valfmt="%.4f")
    s_avail    = Slider(ax_s_avail,    "W availability",  0, 2, valinit=init["avail"],    valstep=0.0001, valfmt="%.4f")
    s_occ      = Slider(ax_s_occ,      "W occupancy",     0, 2, valinit=init["occ"],      valstep=0.0001, valfmt="%.4f")

    def redraw(_=None):
        scores = compute_scores(s_room.val, s_listings.val, s_avail.val, s_occ.val)
        scores = scores.dropna()

        ax_hist.clear()
        ax_hist.hist(scores, bins=60, density=True, alpha=0.4,
                     color="#4c8fd6", label="histogram")

        try:
            if scores.nunique() > 1:
                kde = gaussian_kde(scores, bw_method="scott")
                xs  = np.linspace(scores.min(), scores.max(), 400)
                ax_hist.plot(xs, kde(xs), color="#1a5fa8", linewidth=2, label="KDE")
        except Exception:
            pass

        mean_val   = scores.mean()
        median_val = scores.median()
        pct_commercial = (scores >= mean_val).mean() * 100

        ax_hist.axvline(mean_val,   color="#e05c00", linewidth=1.5,
                        linestyle="--", label=f"mean {mean_val:.2f}")
        ax_hist.axvline(median_val, color="#009966", linewidth=1.5,
                        linestyle=":",  label=f"median {median_val:.2f}")
        ax_hist.plot([], [], " ", label=f"commercial: {pct_commercial:.1f}%")

        ax_hist.set_xlim(scores.quantile(0.01), scores.quantile(0.99))
        ax_hist.set_xlabel("Commercial score")
        ax_hist.set_ylabel("Density")
        ax_hist.set_title("Commercial score distribution")
        ax_hist.legend(fontsize=9)
        fig.canvas.draw_idle()

    s_room.on_changed(redraw)
    s_listings.on_changed(redraw)
    s_avail.on_changed(redraw)
    s_occ.on_changed(redraw)

    redraw()
    plt.show()


# ── Borough commercial-rate analysis ─────────────────────────────────────────

def analyse_commercial_by_borough(
    rental_path="borough_rentals_data.csv",
):
    """
    Scatter plot: % commercial listings vs weighted-median rent per borough.

    Rental data is weighted-averaged across bedroom categories (by count),
    giving a single representative monthly rent figure per borough.
    Bubble size encodes the number of listings in each borough.
    """
    borough_col = Col.NEIGHBOURHOOD_CLEANSED.key

    # ── Aggregate listings ────────────────────────────────────────────────────
    agg = (
        df.groupby(borough_col)[Col.IS_COMMERCIAL.key]
        .agg(total="count", commercial="sum")
        .reset_index()
    )
    agg["pct_commercial"] = agg["commercial"] / agg["total"] * 100

    # ── Load rental data ──────────────────────────────────────────────────────
    rent_raw = pd.read_csv(
        rental_path, skiprows=2,
        usecols=[0, 1, 2, 5], header=0,
    )
    rent_raw.columns = ["borough", "category", "count_raw", "median_raw"]

    def _parse(s):
        if not isinstance(s, str):
            return np.nan
        s = s.strip().replace(",", "").replace(" ", "")
        return np.nan if s in ("..", "-", "") else pd.to_numeric(s, errors="coerce")

    rent_raw["count_n"]  = rent_raw["count_raw"].apply(_parse)
    rent_raw["median_n"] = rent_raw["median_raw"].apply(_parse)
    rent_raw = rent_raw.dropna(subset=["count_n", "median_n"])

    # Weighted average of category medians per borough
    borough_rent = (
        rent_raw
        .assign(weighted=rent_raw["median_n"] * rent_raw["count_n"])
        .groupby("borough")
        .agg(total_w=("count_n", "sum"), weighted_sum=("weighted", "sum"))
        .assign(median_rent=lambda x: x["weighted_sum"] / x["total_w"])
        .reset_index()[["borough", "median_rent"]]
    )

    # ── Join ──────────────────────────────────────────────────────────────────
    merged = agg.merge(
        borough_rent, left_on=borough_col, right_on="borough", how="inner"
    )

    # ── Plot ──────────────────────────────────────────────────────────────────
    _, ax = plt.subplots(figsize=(13, 8))

    sizes = (merged["total"] / merged["total"].max() * 600).clip(lower=40)
    ax.scatter(
        merged["median_rent"], merged["pct_commercial"],
        s=sizes, alpha=0.7, color="#4c8fd6", edgecolors="#1a5fa8", linewidths=0.8,
    )

    for _, row in merged.iterrows():
        ax.annotate(
            row[borough_col],
            (row["median_rent"], row["pct_commercial"]),
            fontsize=7.5, textcoords="offset points", xytext=(6, 3),
        )

    # OLS trend line
    m, b = np.polyfit(merged["median_rent"], merged["pct_commercial"], 1)
    xs = np.linspace(merged["median_rent"].min(), merged["median_rent"].max(), 200)
    ax.plot(xs, m * xs + b, color="#e05c00", linewidth=1.5,
            linestyle="--", label=f"trend  (slope = {m:.4f})")

    ax.set_xlabel("Weighted median rent (£/month)", fontsize=11)
    ax.set_ylabel("% commercial listings", fontsize=11)
    ax.set_title("Commercial Airbnb presence vs borough rental market\n"
                 "(bubble size = number of listings)", fontsize=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.show()


# ── Borough analysis browser ─────────────────────────────────────────────────

def browse_borough_analysis(
    rental_path="borough_rentals_data.csv",
    housing_path="borough_data.csv",
    ward_path="ward_profiles.csv",
):
    """
    Navigable scatter plots comparing % commercial listings per borough against
    various borough-level metrics. Press ← / → (or A / D) to flip between views.

    Views
    -----
    1. Weighted median rent
    2. Total affordable housing completions
    3. Eligible accessible units
    4. M4(2) accessible units (%)
    5. M4(3) wheelchair units (%)
    """
    borough_col = Col.NEIGHBOURHOOD_CLEANSED.key

    # ── Aggregate commercial % per borough ────────────────────────────────────
    agg = (
        df.groupby(borough_col)[Col.IS_COMMERCIAL.key]
        .agg(total="count", commercial="sum")
        .reset_index()
    )
    agg["pct_commercial"] = agg["commercial"] / agg["total"] * 100

    # ── Load rental data ──────────────────────────────────────────────────────
    rent_raw = pd.read_csv(rental_path, skiprows=2, usecols=[0, 1, 2, 5], header=0)
    rent_raw.columns = ["borough", "category", "count_raw", "median_raw"]

    def _parse_rent(s):
        if not isinstance(s, str):
            return np.nan
        s = s.strip().replace(",", "").replace(" ", "")
        return np.nan if s in ("..", "-", "") else pd.to_numeric(s, errors="coerce")

    rent_raw["count_n"]  = rent_raw["count_raw"].apply(_parse_rent)
    rent_raw["median_n"] = rent_raw["median_raw"].apply(_parse_rent)
    rent_raw = rent_raw.dropna(subset=["count_n", "median_n"])

    borough_rent = (
        rent_raw
        .assign(weighted=rent_raw["median_n"] * rent_raw["count_n"])
        .groupby("borough")
        .agg(total_w=("count_n", "sum"), weighted_sum=("weighted", "sum"))
        .assign(median_rent=lambda x: x["weighted_sum"] / x["total_w"])
        .reset_index()[["borough", "median_rent"]]
    )

    # ── Load housing data ─────────────────────────────────────────────────────
    def _parse_housing(s):
        if not isinstance(s, str):
            try:
                return float(s)
            except Exception:
                return np.nan
        return pd.to_numeric(s.strip().replace(",", "").replace("%", ""), errors="coerce")

    housing_raw = pd.read_csv(housing_path)
    housing_raw.columns = [
        "borough", "low_cost_rent", "intermediate", "total_completions",
        "accessible_units", "m4_2_units", "m4_2_pct", "m4_3_units", "m4_3_pct",
    ]
    for col in housing_raw.columns[1:]:
        housing_raw[col] = housing_raw[col].apply(_parse_housing)

    # ── Load ward profile data ────────────────────────────────────────────────
    ward_raw = pd.read_csv(ward_path, encoding="latin-1")
    ward_raw = ward_raw.rename(columns={"Ward name": "borough"})

    ward_col_map = {
        "Median Household income estimate (2012/13)":                         "median_income",
        "% with Level 4 qualifications and above - 2011":                     "pct_level4_qual",
        "Employment rate (16-64) - 2011":                                     "employment_rate_ward",
        "% Households Private Rented - 2011":                                 "pct_private_rented_ward",
        "Population density (persons per sq km) - 2013":                      "pop_density",
        "% BAME - 2011":                                                       "pct_bame",
        "Crime rate - 2014/15":                                               "crime_rate",
        "Average Public Transport Accessibility score - 2014":                "pt_accessibility",
        "% Flat, maisonette or apartment - 2011":                             "pct_flats",
        "Claimant rate of key out-of-work benefits (working age client group) (2014)": "benefit_claimant_rate",
        "% Not Born in UK - 2011":                                            "pct_not_born_uk",
        "Median Age - 2013":                                                  "median_age",
    }

    def _parse_ward(s):
        if not isinstance(s, str):
            try:
                return float(s)
            except Exception:
                return np.nan
        s = s.strip().replace(",", "").replace("%", "").replace("£", "").replace(" ", "")
        return np.nan if s in ("..", "-", "") else pd.to_numeric(s, errors="coerce")

    ward_df = ward_raw[["borough"] + list(ward_col_map.keys())].copy()
    ward_df = ward_df.rename(columns=ward_col_map)
    for col in ward_df.columns[1:]:
        ward_df[col] = ward_df[col].apply(_parse_ward)

    # ── Merge everything ──────────────────────────────────────────────────────
    merged = (
        agg
        .merge(borough_rent, left_on=borough_col, right_on="borough", how="left")
        .merge(housing_raw,  left_on=borough_col, right_on="borough", how="left", suffixes=("", "_h"))
        .merge(ward_df,      left_on=borough_col, right_on="borough", how="left", suffixes=("", "_w"))
    )

    # ── Define views: (x_col, x_label, title) ────────────────────────────────
    views = [
        ("median_rent",           "Weighted median rent (£/month)",                "Commercial % vs Median Rent"),
        ("total_completions",     "Total affordable housing completions",           "Commercial % vs Affordable Housing Completions"),
        ("accessible_units",      "Eligible accessible units completed",            "Commercial % vs Accessible Units Completed"),
        ("m4_2_pct",              "M4(2) accessible units (%)",                    "Commercial % vs M4(2) Accessible Standard (%)"),
        ("m4_3_pct",              "M4(3) wheelchair units (%)",                    "Commercial % vs M4(3) Wheelchair Standard (%)"),
        # ── Ward profile views ────────────────────────────────────────────────
        ("median_income",         "Median household income (£/year)",              "Commercial % vs Median Household Income"),
        ("pct_level4_qual",       "% with Level 4+ qualifications",                "Commercial % vs Higher Education Rate"),
        ("employment_rate_ward",  "Employment rate 16–64 (%)",                     "Commercial % vs Employment Rate"),
        ("pct_private_rented_ward","% households privately rented",                "Commercial % vs Private Rental Rate"),
        ("pop_density",           "Population density (persons/km²)",              "Commercial % vs Population Density"),
        ("pct_bame",              "% BAME population",                             "Commercial % vs BAME Population (%)"),
        ("crime_rate",            "Crime rate (2014/15)",                          "Commercial % vs Crime Rate"),
        ("pt_accessibility",      "Public transport accessibility score",          "Commercial % vs Public Transport Accessibility"),
        ("pct_flats",             "% flats / maisonettes / apartments",            "Commercial % vs Flat Proportion"),
        ("benefit_claimant_rate", "Out-of-work benefit claimant rate (%)",         "Commercial % vs Out-of-Work Benefit Claimant Rate"),
        ("pct_not_born_uk",       "% not born in UK",                             "Commercial % vs Non-UK Born Population (%)"),
        ("median_age",            "Median age (2013)",                             "Commercial % vs Median Age"),
    ]

    idx = [0]

    fig, ax = plt.subplots(figsize=(13, 8))
    plt.subplots_adjust(bottom=0.12)
    fig.text(0.5, 0.02, "← / → or A / D  to navigate", ha="center", fontsize=9, color="grey")

    def draw(i):
        ax.clear()
        x_col, x_label, title = views[i]

        plot_df = merged[[borough_col, "pct_commercial", "total", x_col]].dropna(subset=[x_col, "pct_commercial"])

        sizes = (plot_df["total"] / plot_df["total"].max() * 600).clip(lower=40)
        ax.scatter(
            plot_df[x_col], plot_df["pct_commercial"],
            s=sizes, alpha=0.7, color="#4c8fd6", edgecolors="#1a5fa8", linewidths=0.8,
        )

        for _, row in plot_df.iterrows():
            ax.annotate(
                row[borough_col],
                (row[x_col], row["pct_commercial"]),
                fontsize=7.5, textcoords="offset points", xytext=(6, 3),
            )

        if len(plot_df) >= 2:
            m, b = np.polyfit(plot_df[x_col], plot_df["pct_commercial"], 1)
            y_pred = m * plot_df[x_col] + b
            rmse = np.sqrt(((plot_df["pct_commercial"] - y_pred) ** 2).mean())
            r2 = np.corrcoef(plot_df[x_col], plot_df["pct_commercial"])[0, 1] ** 2
            xs = np.linspace(plot_df[x_col].min(), plot_df[x_col].max(), 200)
            ax.plot(xs, m * xs + b, color="#e05c00", linewidth=1.5,
                    linestyle="--", label=f"slope={m:.4f}  RMSE={rmse:.2f}  R²={r2:.3f}")

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel("% commercial listings", fontsize=11)
        ax.set_title(f"{title}  [{i + 1}/{len(views)}]\n(bubble size = number of listings)", fontsize=12)
        ax.legend(fontsize=9)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("right", "d"):
            idx[0] = (idx[0] + 1) % len(views)
        elif event.key in ("left", "a"):
            idx[0] = (idx[0] - 1) % len(views)
        else:
            return
        draw(idx[0])

    # ── Save all views to PNG ─────────────────────────────────────────────────
    ncols   = 3
    nrows   = (len(views) + ncols - 1) // ncols
    fig_all, axes_all = plt.subplots(nrows, ncols, figsize=(18, 6 * nrows))
    axes_flat = axes_all.flatten()

    for vi, (x_col, x_label, title) in enumerate(views):
        axi = axes_flat[vi]
        plot_df = merged[[borough_col, "pct_commercial", "total", x_col]].dropna(subset=[x_col, "pct_commercial"])
        sizes = (plot_df["total"] / plot_df["total"].max() * 300).clip(lower=20)
        axi.scatter(
            plot_df[x_col], plot_df["pct_commercial"],
            s=sizes, alpha=0.7, color="#4c8fd6", edgecolors="#1a5fa8", linewidths=0.6,
        )
        for _, row in plot_df.iterrows():
            axi.annotate(row[borough_col], (row[x_col], row["pct_commercial"]),
                         fontsize=5, textcoords="offset points", xytext=(4, 2))
        if len(plot_df) >= 2:
            m, b  = np.polyfit(plot_df[x_col], plot_df["pct_commercial"], 1)
            y_pred = m * plot_df[x_col] + b
            rmse  = np.sqrt(((plot_df["pct_commercial"] - y_pred) ** 2).mean())
            r2    = np.corrcoef(plot_df[x_col], plot_df["pct_commercial"])[0, 1] ** 2
            xs    = np.linspace(plot_df[x_col].min(), plot_df[x_col].max(), 200)
            axi.plot(xs, m * xs + b, color="#e05c00", linewidth=1.2,
                     linestyle="--", label=f"slope={m:.4f}  RMSE={rmse:.2f}  R²={r2:.3f}")
            axi.legend(fontsize=7)
        axi.set_xlabel(x_label, fontsize=8)
        axi.set_ylabel("% commercial", fontsize=8)
        axi.set_title(title, fontsize=9)
        axi.tick_params(labelsize=7)

    for vi in range(len(views), len(axes_flat)):
        axes_flat[vi].set_visible(False)

    fig_all.suptitle("Borough-level commercial listing analysis", fontsize=14, y=1.01)
    fig_all.tight_layout()
    save_path = "borough_analysis.png"
    fig_all.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved all views to {save_path}")
    plt.close(fig_all)

    # ── Interactive browser ───────────────────────────────────────────────────
    fig.canvas.mpl_connect("key_press_event", on_key)
    draw(0)
    plt.show()


# ── Debug helpers ─────────────────────────────────────────────────────────────

def debug_host_listings_gt2():
    col = pd.to_numeric(df[Col.HOST_TOTAL_LISTINGS_COUNT.key], errors="coerce")
    pct = (col <= 2).sum() / col.notna().sum() * 100
    print(f"Listings with host_total_listings_count <= 3: {pct:.2f}%")
    return pct


# ── CLI ───────────────────────────────────────────────────────────────────────

STANDARD_FILES = ["listings.csv", "neighbourhoods.csv"]
BOROUGH_FILES  = ["borough_data.csv", "borough_rentals_data.csv", "ward_profiles.csv"]


class _CliFormatter(argparse.ArgumentDefaultsHelpFormatter,
                    argparse.RawDescriptionHelpFormatter):
    """Combined formatter: shows defaults and preserves epilog/description newlines."""


def parse_args():
    parser = argparse.ArgumentParser(
        prog="plotting",
        description=(
            "Airbnb listings analysis suite. Each flag selects an analysis to "
            "run; multiple flags can be combined in a single invocation."
        ),
        formatter_class=_CliFormatter,
        epilog=(
            "Examples:\n"
            "  python plotting.py --correlation-matrices\n"
            "  python plotting.py --city paris --distributions --commercial-score\n"
            "  python plotting.py --borough-analysis        # london only — needs council data\n"
        ),
    )
    parser.add_argument(
        "--city", default="london", metavar="FOLDER",
        help=f"City data folder (must contain {', '.join(STANDARD_FILES)}).",
    )

    standard = parser.add_argument_group(
        "standard analyses (any city — Airbnb listings only)"
    )
    standard.add_argument("--correlation-matrices", action="store_true",
                          help="Plot Pearson / Kendall / Spearman correlation matrices.")
    standard.add_argument("--distributions", action="store_true",
                          help="Open the interactive feature-distribution browser.")
    standard.add_argument("--commercial-score", action="store_true",
                          help="Open the commercial-score distribution with weight sliders.")
    standard.add_argument("--optimise-weights", action="store_true",
                          help="Differential-evolution fit of commercial-score weights.")
    standard.add_argument("--debug-listings", action="store_true",
                          help="Print the share of listings with host_total_listings_count <= 3.")

    borough = parser.add_argument_group(
        "borough analyses (London council data — non-standard, requires "
        + ", ".join(BOROUGH_FILES) + ")"
    )
    borough.add_argument("--borough-commercial", action="store_true",
                         help="Scatter %% commercial listings vs borough median rent.")
    borough.add_argument("--borough-analysis", action="store_true",
                         help="Multi-view borough analysis browser (rent, housing, ward profiles).")

    args = parser.parse_args()

    if not any([
        args.correlation_matrices, args.distributions, args.commercial_score,
        args.optimise_weights, args.debug_listings,
        args.borough_commercial, args.borough_analysis,
    ]):
        parser.print_help()
        sys.exit(0)

    return args


def _check_files(files, kind):
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit(
            f"Error: missing {kind} data file(s) in '{os.getcwd()}': "
            + ", ".join(missing)
        )


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    args = parse_args()

    if not os.path.isdir(args.city):
        sys.exit(f"Error: city folder '{args.city}' does not exist.")
    os.chdir(args.city)

    _check_files(STANDARD_FILES, "standard Airbnb")

    if args.borough_commercial or args.borough_analysis:
        _check_files(BOROUGH_FILES, "borough (London council)")

    # Deferred so ingest reads listings.csv from the city folder above.
    from ingest import df
    from processing import kde2d, get_corr_cols, build_corr_df, optimise_weights

    if args.correlation_matrices:
        plot_correlation_matrices()
    if args.distributions:
        browse_distributions()
    if args.commercial_score:
        browse_commercial_score()
    if args.optimise_weights:
        optimise_weights(workers=os.cpu_count() - 1, n_restarts=5)
    if args.borough_commercial:
        analyse_commercial_by_borough()
    if args.borough_analysis:
        browse_borough_analysis()
    if args.debug_listings:
        debug_host_listings_gt2()