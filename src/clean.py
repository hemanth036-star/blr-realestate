"""Data cleaning pipeline for Bangalore house price listings.

Raw data issues handled:
  - total_sqft has ranges ("1133 - 1384") and mixed units (Sq. Meter, Sq. Yards, Acres...)
  - size is free text ("2 BHK", "4 Bedroom", "1 RK")
  - 1,300+ locations, most with very few listings
  - outliers: tiny sqft per bedroom, extreme price/sqft, more bathrooms than rooms

Usage:  python -m src.clean
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bengaluru_house_prices.csv"
CLEAN = ROOT / "data" / "processed" / "houses_clean.csv"

MIN_LISTINGS_PER_LOCATION = 10   # rarer locations are grouped into "Other"
MIN_SQFT_PER_BHK = 300
MAX_SQFT = 15_000                # residential homes, not land parcels
MAX_BHK = 10
PPS_BOUNDS = (1_500, 50_000)     # ₹ per sqft sanity range for Bangalore

UNIT_TO_SQFT = {
    "Sq. Meter": 10.7639, "Sq. Yards": 9.0, "Acres": 43560.0, "Cents": 435.6,
    "Guntha": 1089.0, "Grounds": 2400.0, "Perch": 272.25,
}


def parse_sqft(value: str) -> float:
    """'1200' -> 1200, '1133 - 1384' -> 1258.5, '34.46Sq. Meter' -> 370.9"""
    s = str(value).strip()
    if " - " in s:
        a, b = s.split(" - ")
        try:
            return (float(a) + float(b)) / 2
        except ValueError:
            return np.nan
    for unit, factor in UNIT_TO_SQFT.items():
        if s.endswith(unit):
            try:
                return float(s.replace(unit, "")) * factor
            except ValueError:
                return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_bhk(size: str) -> float:
    """'2 BHK' / '4 Bedroom' / '1 RK' -> number of bedrooms"""
    m = re.match(r"(\d+)", str(size))
    return float(m.group(1)) if m else np.nan


def remove_pps_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Within each location, keep listings whose price/sqft is within mean ± 1 std."""
    grp = df.groupby("location")["price_per_sqft"]
    m, s = grp.transform("mean"), grp.transform("std")
    keep = s.isna() | ((df["price_per_sqft"] > m - s) & (df["price_per_sqft"] <= m + s))
    return df[keep]


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    log = []
    n0 = len(df)
    log.append(("raw listings", n0))

    df = df.drop(columns=["society"])              # 41% missing, not useful for pricing
    df = df.dropna(subset=["location", "size", "bath"])
    log.append(("after dropping missing location/size/bath", len(df)))

    df["area_type"] = df["area_type"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["location"] = df["location"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["bhk"] = df["size"].map(parse_bhk)
    df["total_sqft"] = df["total_sqft"].map(parse_sqft)
    df["ready_to_move"] = (df["availability"] == "Ready To Move").astype(int)
    df["balcony"] = df["balcony"].fillna(df["balcony"].median())
    df = df.dropna(subset=["bhk", "total_sqft"])
    log.append(("after parsing sqft/BHK", len(df)))

    # price is in lakhs (1 lakh = ₹100,000)
    df["price_per_sqft"] = df["price"] * 1e5 / df["total_sqft"]

    # group rare locations
    counts = df["location"].value_counts()
    rare = counts[counts <= MIN_LISTINGS_PER_LOCATION].index
    df["location"] = df["location"].where(~df["location"].isin(rare), "Other")

    # business-rule outliers
    df = df[df["total_sqft"] / df["bhk"] >= MIN_SQFT_PER_BHK]
    log.append((f"after removing < {MIN_SQFT_PER_BHK} sqft per bedroom", len(df)))
    df = df[df["bath"] <= df["bhk"] + 2]
    log.append(("after removing bath > bedrooms + 2", len(df)))
    df = df[df["total_sqft"].between(300, MAX_SQFT) & (df["bhk"] <= MAX_BHK)
            & df["price_per_sqft"].between(*PPS_BOUNDS)]
    log.append(("after global sanity bounds (sqft, BHK, ₹/sqft)", len(df)))

    # statistical outliers (price/sqft within each location)
    df = remove_pps_outliers(df)
    log.append(("after location-wise price/sqft outlier removal", len(df)))

    df = df[["location", "area_type", "availability", "ready_to_move", "bhk", "bath",
             "balcony", "total_sqft", "price", "price_per_sqft"]].reset_index(drop=True)
    df[["bhk", "bath", "balcony"]] = df[["bhk", "bath", "balcony"]].astype(int)

    if verbose:
        for step, n in log:
            print(f"  {step:<50} {n:>6,}")
        print(f"  kept {len(df)/n0:.0%} of listings | {df.location.nunique()} locations")
    return df


def main():
    raw = pd.read_csv(RAW)
    df = clean(raw)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)
    print(f"Saved -> {CLEAN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
