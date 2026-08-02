"""
Data quality assessment before training / signal generation.
Produces a DataQualityReport that flows through the pipeline so the
signal engine can be honest about what it doesn't know.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
import pandas as pd


# Minimum rows needed for sequence models (60-step lookback)
MIN_ROWS_SEQUENCE = 60
# Ideal rows for reliable ML (1 year of trading days)
IDEAL_ROWS = 252


@dataclass
class DataQualityReport:
    price_row_count: int = 0
    missing_volume_pct: float = 0.0
    max_date_gap_days: int = 0
    stale_days: int = 0
    nan_pct_after_enrich: float = 0.0
    enrichment_succeeded: bool = True
    quality_score: float = 1.0
    flags: list[str] = field(default_factory=list)

    @property
    def has_sufficient_data(self) -> bool:
        return self.price_row_count >= MIN_ROWS_SEQUENCE

    @property
    def is_stale(self) -> bool:
        return self.stale_days > 5

    def do_not_trade_reason(self) -> str | None:
        """Return a do-not-trade state string if the data isn't good enough to trade on."""
        if self.price_row_count < MIN_ROWS_SEQUENCE:
            return "INSUFFICIENT_DATA"
        if self.stale_days > 5:
            return "STALE_DATA"
        return None


def assess(df: pd.DataFrame, enrichment_succeeded: bool = True) -> DataQualityReport:
    """Build a DataQualityReport from the enriched price DataFrame."""
    report = DataQualityReport(enrichment_succeeded=enrichment_succeeded)
    report.price_row_count = len(df)

    if len(df) == 0:
        report.flags.append("insufficient_data")
        report.quality_score = 0.0
        return report

    # Missing / zero volume
    if "volume" in df.columns:
        zero_vol = int((df["volume"] == 0).sum())
        report.missing_volume_pct = round(zero_vol / len(df), 4)

    # Largest gap between consecutive trading dates
    try:
        idx = pd.to_datetime(df.index)
        gaps = idx.to_series().diff().dt.days.dropna()
        if len(gaps):
            report.max_date_gap_days = int(gaps.max())
    except Exception:
        pass

    # Days since last price (calendar days → approximate trading days)
    try:
        last_date = pd.to_datetime(df.index[-1]).date()
        cal_days = (date.today() - last_date).days
        # Subtract weekends: roughly 2/7 of calendar days
        report.stale_days = max(0, cal_days - (cal_days // 7) * 2)
    except Exception:
        pass

    # NaN density across the full enriched frame
    total_cells = df.shape[0] * df.shape[1]
    if total_cells > 0:
        nan_cells = int(df.isnull().sum().sum())
        report.nan_pct_after_enrich = round(nan_cells / total_cells, 4)

    # ── Flags ────────────────────────────────────────────────────────────────────
    if report.price_row_count < MIN_ROWS_SEQUENCE:
        report.flags.append("insufficient_data")
    elif report.price_row_count < IDEAL_ROWS:
        report.flags.append("limited_history")

    if report.missing_volume_pct > 0.10:
        report.flags.append("missing_volume")

    if report.max_date_gap_days > 10:
        report.flags.append("date_gaps")

    if report.stale_days > 5:
        report.flags.append("stale_data")

    if report.nan_pct_after_enrich > 0.30:
        report.flags.append("high_nan_rate")

    if not enrichment_succeeded:
        report.flags.append("enrichment_partial")

    # ── Score ────────────────────────────────────────────────────────────────────
    score = 1.0

    if report.price_row_count < MIN_ROWS_SEQUENCE:
        score = 0.05  # essentially unusable
    elif report.price_row_count < IDEAL_ROWS:
        score -= 0.15

    if report.missing_volume_pct > 0.10:
        score -= 0.10
    if report.max_date_gap_days > 10:
        score -= 0.10
    if report.stale_days > 5:
        score -= 0.25
    elif report.stale_days > 2:
        score -= 0.08
    if report.nan_pct_after_enrich > 0.30:
        score -= 0.10
    if not enrichment_succeeded:
        score -= 0.05

    report.quality_score = round(max(0.0, min(1.0, score)), 3)
    return report
