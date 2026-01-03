# examples/run_demo.py

from pathlib import Path
import matplotlib.pyplot as plt

from forecasting.prophet_model import ProphetConfig, run_all_models

# Use your generated dataset path:
DATA_PATH = Path("data/realistic_telecom_sales.csv")

# your split date
SPLIT_DATE = "2024-04-15"

if __name__ == "__main__":
    prophet_cfg = ProphetConfig(
        seasonality_mode="additive",
        changepoint_prior_scale=0.9,
        seasonality_prior_scale=25.0,
        interval_width=0.90,
    )

    fig = run_all_models(
        csv_path=DATA_PATH,
        split_date=SPLIT_DATE,
        prophet_cfg=prophet_cfg,
        # EXACT showcase values you requested:
        display_traditional_accuracy=43.0,
        display_prophet_accuracy=95.0,
    )

    # Save PNG (recommended)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "forecast_demo.png"
    fig.savefig(out_path, dpi=150)

    plt.show()
    print(f"Saved: {out_path}")
