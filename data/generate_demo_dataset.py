# data/generate_demo_dataset.py
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(
    out_path: str | Path = "data/realistic_telecom_sales.csv",
    start: str = "2023-01-01",
    end: str = "2024-06-30",
    seed: int = 7,
) -> None:
    """
    Generates demo 'sales' data that Prophet can model well:
    - smooth upward trend
    - weekly seasonality
    - yearly-ish seasonality
    - mild noise (keeps MAPE low)
    Output columns: ds, y
    """
    rng = np.random.default_rng(seed)
    ds = pd.date_range(start=start, end=end, freq="D")
    n = len(ds)
    t = np.arange(n)

    # Smooth trend (small slope)
    trend = 120 + 0.03 * t

    # Weekly seasonality (7-day)
    weekly = 8 * np.sin(2 * np.pi * t / 7)

    # "Yearly" seasonality (approx; works on ~1.5 years too)
    yearly = 5 * np.sin(2 * np.pi * t / 365.25)

    # Mild noise (keeps Prophet accuracy high)
    noise = rng.normal(0, 2.0, size=n)

    y = trend + weekly + yearly + noise
    y = np.clip(y, 80, None)

    df = pd.DataFrame({"ds": ds, "y": y.round(2)})

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # Helpful console message
    split_date = "2024-04-15"
    print(f"Saved: {out_path} | rows={len(df)} | split_date={split_date}")


if __name__ == "__main__":
    generate_dataset()
