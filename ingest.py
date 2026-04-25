import os
import ast
import multiprocessing as _mp

import numpy as np
import pandas as pd

from globals import Col, ColType


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_amenity_count(val):
    try:
        return len(ast.literal_eval(val))
    except Exception:
        return np.nan


def calculate_commercial_score(row) -> float:
    """
    Calculate a commercial-intent score for a listing.

    Weights are unit-normalised values from differential evolution optimisation.

    room_type is 'Entire home/apt' or 'Hotel room'  → W_ROOM_TYPE (binary)
    host_total_listings_count                       → W_HOST_LISTINGS * count
    availability_365 > 0                            → W_AVAILABILITY * avail
    estimated_occupancy_l365d                       → W_OCCUPANCY * occupancy
    """
    W_ROOM_TYPE     = 0.9939
    W_HOST_LISTINGS = 0.0308
    W_AVAILABILITY  = 0.1063
    W_OCCUPANCY     = 0.0019

    score = 0.0

    if row[Col.ROOM_TYPE.key] in ("Entire home/apt", "Hotel room"):
        score += W_ROOM_TYPE

    listings = row[Col.HOST_TOTAL_LISTINGS_COUNT.key]
    if pd.notna(listings):
        score += W_HOST_LISTINGS * listings

    avail = row[Col.AVAILABILITY_365.key]
    if pd.notna(avail) and avail > 0:
        score += W_AVAILABILITY * avail

    occ = row[Col.ESTIMATED_OCCUPANCY_L365D.key]
    if pd.notna(occ):
        score += W_OCCUPANCY * occ

    return score


# ── Load (cached) ─────────────────────────────────────────────────────────────

SOURCE_PATH = "listings.csv"
CACHE_PATH  = "listings_clean.parquet"

_is_worker = _mp.current_process().name != 'MainProcess'

_cache_valid = (
    not _is_worker
    and os.path.exists(CACHE_PATH)
    and os.path.getmtime(CACHE_PATH) > os.path.getmtime(SOURCE_PATH)
)

if _is_worker:
    df = None
elif _cache_valid:
    df = pd.read_parquet(CACHE_PATH)
    print(f"Loaded {len(df):,} listings from cache")
else:
    df = pd.read_csv(SOURCE_PATH, low_memory=False)

    # ── Clean price ───────────────────────────────────────────────────────────
    df[Col.PRICE.key] = (
        df[Col.PRICE.key]
        .astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .pipe(pd.to_numeric, errors="coerce")
    )

    # ── Clean percentage columns ──────────────────────────────────────────────
    for col in (Col.HOST_RESPONSE_RATE, Col.HOST_ACCEPTANCE_RATE):
        df[col.key] = (
            df[col.key]
            .astype(str)
            .str.replace("%", "")
            .pipe(pd.to_numeric, errors="coerce")
        )

    # ── Boolean columns ───────────────────────────────────────────────────────
    for col in Col.of_type(ColType.BOOLEAN):
        if col.key in df.columns:
            df[col.key] = df[col.key].map({"t": True, "f": False})

    # ── Date columns ──────────────────────────────────────────────────────────
    for col in Col.of_type(ColType.DATE):
        if col.key in df.columns:
            df[col.key] = pd.to_datetime(df[col.key], errors="coerce")

    # ── Numeric coercions ─────────────────────────────────────────────────────
    for col in Col.of_type(ColType.NUMERIC):
        if col.key in df.columns:
            df[col.key] = pd.to_numeric(df[col.key], errors="coerce")

    # ── Amenities: parse list length ──────────────────────────────────────────
    df[Col.AMENITY_COUNT.key] = df[Col.AMENITIES.key].apply(parse_amenity_count)

    df.to_parquet(CACHE_PATH, index=False)
    print(f"Loaded {len(df):,} listings | cache written to {CACHE_PATH}")


# ── Compute commercial score and is_commercial flag (always derived fresh) ────

if not _is_worker:
    df[Col.COMMERCIAL_SCORE.key] = df.apply(calculate_commercial_score, axis=1)
    _mean_score = df[Col.COMMERCIAL_SCORE.key].mean()
    df[Col.IS_COMMERCIAL.key] = (df[Col.COMMERCIAL_SCORE.key] >= _mean_score).astype(int)


# ── Vectorised score components (precomputed once for speed) ──────────────────
# These mirror the logic in calculate_commercial_score for fast bulk evaluation.

if not _is_worker:
    _S_ROOM     = df[Col.ROOM_TYPE.key].isin(["Entire home/apt", "Hotel room"]).to_numpy(dtype=float)
    _S_LIST     = pd.to_numeric(df[Col.HOST_TOTAL_LISTINGS_COUNT.key], errors="coerce").fillna(0).to_numpy()
    _S_AVAIL    = np.where(
        pd.to_numeric(df[Col.AVAILABILITY_365.key], errors="coerce").fillna(0) > 0,
        pd.to_numeric(df[Col.AVAILABILITY_365.key], errors="coerce").fillna(0), 0.0,
    )
    _S_OCC      = pd.to_numeric(df[Col.ESTIMATED_OCCUPANCY_L365D.key], errors="coerce").fillna(0).to_numpy()
else:
    _S_ROOM = _S_LIST = _S_AVAIL = _S_OCC = None


def _vec_scores(w_room: float, w_listings: float, w_avail: float, w_occ: float) -> np.ndarray:
    """Return a score array for every listing given the four weights."""
    return _S_ROOM * w_room + _S_LIST * w_listings + _S_AVAIL * w_avail + _S_OCC * w_occ
