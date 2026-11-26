"""Data download module for Phase 7: Real-Market Data Evaluation.

Downloads:
1. Daily stock history and dividends for AAPL, MSFT, JPM, XOM, JNJ (2012-01-01 to latest, auto_adjust=False).
2. Risk-free Treasury rates from FRED: DGS1 (1-year) and DGS3MO (3-month), with ^IRX fallback.
3. AAPL listed put option chain snapshot (expiry nearest 90 days).
4. Manifest recording timestamp, source, SHA-256 checksum, and file size.
"""
import os
import sys
import time
import json
import hashlib
from datetime import datetime, date
from pathlib import Path
import urllib.request
import pandas as pd
import yfinance as yf

RAW_DATA_DIR = Path("data/raw")


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def download_stock_data(tickers, start_date="2012-01-01", manifest_records=None):
    if manifest_records is None:
        manifest_records = []
    
    for ticker in tickers:
        print(f"Downloading stock data for {ticker} from {start_date} to latest (auto_adjust=False)...")
        max_retries = 3
        df = None
        for attempt in range(max_retries):
            try:
                t = yf.Ticker(ticker)
                # Fetch full history with auto_adjust=False to retain both Close and Adj Close
                df = t.history(start=start_date, auto_adjust=False, actions=True)
                if df is not None and not df.empty:
                    break
            except Exception as e:
                print(f"  Attempt {attempt + 1} failed for {ticker}: {e}. Retrying with backoff...")
                time.sleep(2 ** attempt)
        
        if df is None or df.empty:
            raise RuntimeError(f"Failed to download data for {ticker} after {max_retries} attempts.")
        
        out_path = RAW_DATA_DIR / f"{ticker}.csv"
        # Reset index so Date is a column
        df.reset_index(inplace=True)
        # Convert Date to string YYYY-MM-DD
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
        df.to_csv(out_path, index=False)
        
        sha = compute_sha256(out_path)
        manifest_records.append({
            "filename": out_path.name,
            "filepath": str(out_path).replace("\\", "/"),
            "source": f"yfinance: {ticker} (auto_adjust=False, actions=True)",
            "start_date": start_date,
            "rows": len(df),
            "download_timestamp": datetime.now().isoformat(),
            "sha256": sha,
            "size_bytes": out_path.stat().st_size,
        })
        print(f"  Saved {ticker}.csv: {len(df)} rows, SHA-256: {sha[:12]}...")
        time.sleep(0.5)  # Throttle


def download_fred_rate(series_id, manifest_records=None):
    if manifest_records is None:
        manifest_records = []
    
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    out_path = RAW_DATA_DIR / f"{series_id}.csv"
    print(f"Downloading FRED series {series_id} from {url}...")
    
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    )
    success = False
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                content = resp.read()
            with open(out_path, "wb") as f:
                f.write(content)
            # Verify valid CSV
            df = pd.read_csv(out_path)
            if len(df) > 10 and series_id in df.columns:
                success = True
                break
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed for {series_id}: {e}")
            time.sleep(2 ** attempt)
            
    if not success:
        print(f"  FRED download failed for {series_id}. Trying fallback...")
        if series_id == "DGS1" or series_id == "DGS3MO":
            # Fallback to ^IRX from yfinance (13-week Treasury bill index)
            print("  Falling back to yfinance ^IRX for risk-free proxy...")
            t_irx = yf.Ticker("^IRX")
            df_irx = t_irx.history(start="2012-01-01", auto_adjust=False)
            df_irx.reset_index(inplace=True)
            df_irx["Date"] = pd.to_datetime(df_irx["Date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
            fallback_df = pd.DataFrame({
                "DATE": df_irx["Date"],
                series_id: df_irx["Close"]
            })
            fallback_df.to_csv(out_path, index=False)
            source_desc = "yfinance fallback: ^IRX"
        else:
            raise RuntimeError(f"Could not download FRED series {series_id}")
    else:
        source_desc = f"FRED: {url}"
        
    sha = compute_sha256(out_path)
    df_check = pd.read_csv(out_path)
    manifest_records.append({
        "filename": out_path.name,
        "filepath": str(out_path).replace("\\", "/"),
        "source": source_desc,
        "series_id": series_id,
        "rows": len(df_check),
        "download_timestamp": datetime.now().isoformat(),
        "sha256": sha,
        "size_bytes": out_path.stat().st_size,
    })
    print(f"  Saved {series_id}.csv: {len(df_check)} rows, SHA-256: {sha[:12]}...")
    time.sleep(0.5)


def download_aapl_options(manifest_records=None):
    if manifest_records is None:
        manifest_records = []
    
    print("Downloading AAPL options chain snapshot (expiry nearest 90 days)...")
    ticker = yf.Ticker("AAPL")
    expirations = ticker.options
    if not expirations:
        raise RuntimeError("No option expirations returned for AAPL")
    
    today = date.today()
    target_days = 90
    best_exp = None
    min_diff = float("inf")
    
    for exp_str in expirations:
        exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
        days_to_exp = (exp_dt - today).days
        diff = abs(days_to_exp - target_days)
        if diff < min_diff:
            min_diff = diff
            best_exp = exp_str
            best_days = days_to_exp
            
    print(f"  Selected expiry: {best_exp} ({best_days} days to expiry, closest to {target_days} days)")
    chain = ticker.option_chain(best_exp)
    puts_df = chain.puts.copy()
    
    # Also fetch current underlying price
    fast_info = getattr(ticker, "fast_info", None)
    if fast_info and "last_price" in fast_info:
        spot_price = float(fast_info["last_price"])
    else:
        hist_today = ticker.history(period="1d")
        spot_price = float(hist_today["Close"].iloc[-1]) if not hist_today.empty else 0.0
        
    out_path = RAW_DATA_DIR / f"AAPL_puts_{best_exp}.csv"
    meta_path = RAW_DATA_DIR / f"AAPL_puts_{best_exp}_meta.json"
    
    puts_df.to_csv(out_path, index=False)
    
    meta = {
        "ticker": "AAPL",
        "expiration": best_exp,
        "download_date": today.isoformat(),
        "days_to_expiry": best_days,
        "underlying_spot": spot_price,
        "total_put_contracts": len(puts_df),
        "columns": list(puts_df.columns),
        "note": "One-day snapshot via yfinance. Historical option chains are not available."
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    sha_puts = compute_sha256(out_path)
    sha_meta = compute_sha256(meta_path)
    
    manifest_records.append({
        "filename": out_path.name,
        "filepath": str(out_path).replace("\\", "/"),
        "source": f"yfinance: AAPL option_chain('{best_exp}').puts",
        "expiration": best_exp,
        "days_to_expiry": best_days,
        "underlying_spot": spot_price,
        "rows": len(puts_df),
        "download_timestamp": datetime.now().isoformat(),
        "sha256": sha_puts,
        "size_bytes": out_path.stat().st_size,
    })
    manifest_records.append({
        "filename": meta_path.name,
        "filepath": str(meta_path).replace("\\", "/"),
        "source": "metadata snapshot",
        "download_timestamp": datetime.now().isoformat(),
        "sha256": sha_meta,
        "size_bytes": meta_path.stat().st_size,
    })
    print(f"  Saved {out_path.name}: {len(puts_df)} contracts, spot = {spot_price}, SHA-256: {sha_puts[:12]}...")


def main():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_records = []
    
    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
    print("=" * 60)
    print("Phase 7 Raw Data Download Protocol")
    print("=" * 60)
    
    # 1. Stocks
    download_stock_data(tickers, start_date="2012-01-01", manifest_records=manifest_records)
    
    # 2. Risk-free Treasury rates
    download_fred_rate("DGS1", manifest_records=manifest_records)
    download_fred_rate("DGS3MO", manifest_records=manifest_records)
    
    # 3. AAPL options snapshot
    download_aapl_options(manifest_records=manifest_records)
    
    # 4. Save manifest
    manifest_path = RAW_DATA_DIR / "download_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_records, f, indent=2)
    print(f"\nSaved raw data download manifest to {manifest_path} ({len(manifest_records)} files recorded).")
    print("=" * 60)


if __name__ == "__main__":
    main()
