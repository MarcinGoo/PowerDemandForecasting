import argparse
import os
import time
from typing import Optional
import requests
import pandas as pd

PSE_API_URL = "https://api.raporty.pse.pl/api/his-wlk-cal"


def fetch_pse_history(
    max_pages: int = 400,
    start_date: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Fetches historical power demand and generation data from the PSE API page by page.

    Args:
        max_pages (int): Maximum number of API pages to fetch (100 15-min records per page, ~1 day).
        start_date (Optional[str]): Optional start date filter in YYYY-MM-DD format (OData dtime ge filter).
        verbose (bool): Whether to display progress logs.

    Returns:
        pd.DataFrame: Chronologically sorted and cleaned DataFrame with energy data.
    """
    url = PSE_API_URL
    params = {"$filter": f"dtime ge '{start_date}'"} if start_date else None
    headers = {"User-Agent": "Mozilla/5.0"}
    all_records = []
    fetched_pages = 0

    if verbose:
        range_info = f" from {start_date}" if start_date else ""
        print(f"Started fetching data from PSE{range_info} (maximum {max_pages} pages)...")

    while url and fetched_pages < max_pages:
        try:
            response = requests.get(
                url,
                params=params if fetched_pages == 0 else None,
                headers=headers,
                verify=True,
                timeout=20,
            )
        except requests.RequestException as e:
            if verbose:
                print(f"Connection error: {e}")
            break

        if response.status_code != 200:
            if verbose:
                print(f"HTTP Error {response.status_code}")
            break

        data = response.json()
        records = data.get("value", [])
        if not records:
            break
        all_records.extend(records)

        url = data.get("nextLink")
        fetched_pages += 1

        if verbose and fetched_pages % 25 == 0:
            print(f"Fetched {fetched_pages} pages ({len(all_records)} rows)...")

        time.sleep(0.05)  # Short pause to prevent rate limiting

    if verbose:
        print(f"Fetching completed! Total records fetched: {len(all_records)} across {fetched_pages} pages.")

    if not all_records:
        return pd.DataFrame()

    # Create and clean DataFrame
    df = pd.DataFrame(all_records)
    selected_columns = ["dtime", "demand", "pv", "wi", "jg"]
    existing_cols = [c for c in selected_columns if c in df.columns]
    df = df[existing_cols].copy()

    if "dtime" in df.columns:
        # PSE marks the repeated October DST hour as '02a:MM:SS'; drop it to keep a clean 1h local timeline
        dst_repeat_mask = df["dtime"].astype(str).str.contains(r"\d{2}a:", regex=True, na=False)
        if dst_repeat_mask.any():
            df = df.loc[~dst_repeat_mask].copy()
        df["dtime"] = pd.to_datetime(df["dtime"])

    numeric_cols = ["demand", "pv", "wi", "jg"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates(subset=["dtime"]).sort_values("dtime").reset_index(drop=True)
    if "demand" in df.columns:
        df = df.dropna(subset=["demand"]).reset_index(drop=True)

    # Feature engineering for RES and net demand
    if "pv" in df.columns and "wi" in df.columns:
        df["oze_total"] = df["pv"] + df["wi"]
        if "demand" in df.columns:
            df["net_demand"] = df["demand"] - df["oze_total"]

    return df


if __name__ == "__main__":
    default_start = (pd.Timestamp.today().normalize() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(description="Fetching historical data from PSE API")
    parser.add_argument(
        "--days",
        type=int,
        default=400,
        help="Maximum number of API pages (~days) to fetch (default: 400)",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=default_start,
        help=f"Start date filter YYYY-MM-DD (default: 365 days ago, e.g. {default_start})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/pse_energy_data.csv",
        help="CSV file save path",
    )
    args = parser.parse_args()

    df_result = fetch_pse_history(max_pages=args.days, start_date=args.start_date)
    if not df_result.empty:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        df_result.to_csv(args.output, index=False)
        print(
            f"Successfully saved {len(df_result)} records "
            f"({df_result['dtime'].min()} to {df_result['dtime'].max()}) to '{args.output}'"
        )
    else:
        print("No data fetched.")
