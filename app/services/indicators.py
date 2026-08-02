import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app.models.indicator import TechnicalIndicator
from app.services.data_fetcher import get_price_dataframe
import ta


def compute_and_store_indicators(db: Session, stock_id: int) -> int:
    df = get_price_dataframe(db, stock_id, limit=600)
    if len(df) < 30:
        return 0

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    df["sma_20"] = ta.trend.sma_indicator(close, window=20)
    df["sma_50"] = ta.trend.sma_indicator(close, window=50)
    df["sma_200"] = ta.trend.sma_indicator(close, window=200)
    df["ema_12"] = ta.trend.ema_indicator(close, window=12)
    df["ema_26"] = ta.trend.ema_indicator(close, window=26)

    macd_obj = ta.trend.MACD(close)
    df["macd"] = macd_obj.macd()
    df["macd_signal"] = macd_obj.macd_signal()
    df["macd_hist"] = macd_obj.macd_diff()

    df["rsi_14"] = ta.momentum.rsi(close, window=14)

    bb = ta.volatility.BollingerBands(close, window=20)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()

    df["atr_14"] = ta.volatility.average_true_range(high, low, close, window=14)
    df["volume_sma_20"] = ta.trend.sma_indicator(volume.astype(float), window=20)

    df = df.dropna(subset=["sma_20", "rsi_14"])

    rows_upserted = 0
    for idx_date, row in df.iterrows():
        def _f(v):
            return float(v) if pd.notna(v) else None

        stmt = (
            insert(TechnicalIndicator)
            .values(
                stock_id=stock_id,
                indicator_date=idx_date,
                sma_20=_f(row["sma_20"]),
                sma_50=_f(row["sma_50"]),
                sma_200=_f(row["sma_200"]),
                ema_12=_f(row["ema_12"]),
                ema_26=_f(row["ema_26"]),
                macd=_f(row["macd"]),
                macd_signal=_f(row["macd_signal"]),
                macd_hist=_f(row["macd_hist"]),
                rsi_14=_f(row["rsi_14"]),
                bb_upper=_f(row["bb_upper"]),
                bb_mid=_f(row["bb_mid"]),
                bb_lower=_f(row["bb_lower"]),
                atr_14=_f(row["atr_14"]),
                volume_sma_20=int(row["volume_sma_20"]) if pd.notna(row["volume_sma_20"]) else None,
            )
            .on_conflict_do_update(
                index_elements=["stock_id", "indicator_date"],
                set_={
                    "sma_20": _f(row["sma_20"]),
                    "rsi_14": _f(row["rsi_14"]),
                    "macd": _f(row["macd"]),
                    "rsi_14": _f(row["rsi_14"]),
                },
            )
        )
        db.execute(stmt)
        rows_upserted += 1

    db.commit()
    return rows_upserted
