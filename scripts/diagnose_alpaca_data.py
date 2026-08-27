from __future__ import annotations

from datetime import UTC, datetime, timedelta

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from imperalx.config import get_secrets


def main() -> None:
    secrets = get_secrets()

    if not secrets.has_alpaca:
        raise RuntimeError("Alpaca credentials are missing")

    client = StockHistoricalDataClient(
        secrets.alpaca_api_key,
        secrets.alpaca_secret_key,
    )

    symbol = "SPY"
    now = datetime.now(UTC)

    print("=" * 70)
    print("RAW ALPACA DATA DIAGNOSTIC")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Raw latest quote — deliberately no ImperalX freshness
    # ---------------------------------------------------------
    print("\n[1] RAW LATEST QUOTE")

    quote_req = StockLatestQuoteRequest(
        symbol_or_symbols=symbol,
        feed="iex",
    )

    raw_quote = client.get_stock_latest_quote(quote_req)
    q = raw_quote[symbol]

    print(f"timestamp : {q.timestamp}")
    print(f"bid       : {q.bid_price}")
    print(f"ask       : {q.ask_price}")
    print(f"bid size  : {q.bid_size}")
    print(f"ask size  : {q.ask_size}")

    if q.timestamp is not None:
        quote_age = (
            now - q.timestamp.astimezone(UTC)
        ).total_seconds()
        print(f"age sec   : {quote_age:.0f}")

    # ---------------------------------------------------------
    # 2. Raw daily bars
    # ---------------------------------------------------------
    print("\n[2] RAW DAILY BARS")

    bar_req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(1, TimeFrameUnit.Day),
        start=now - timedelta(days=10),
        end=now,
        feed="iex",
    )

    raw_bars = client.get_stock_bars(bar_req)

    rows = raw_bars.data.get(symbol, [])

    for row in rows:
        print(
            f"{row.timestamp} | "
            f"O={row.open} "
            f"H={row.high} "
            f"L={row.low} "
            f"C={row.close}"
        )

    # ---------------------------------------------------------
    # 3. Market clock
    # ---------------------------------------------------------
    print("\n[3] MARKET CLOCK")

    from alpaca.trading.client import TradingClient

    trading = TradingClient(
        secrets.alpaca_api_key,
        secrets.alpaca_secret_key,
        paper=True,
    )

    clock = trading.get_clock()
    print(f"time       : {clock.timestamp}")
    print(f"is_open    : {clock.is_open}")
    print(f"next_open  : {clock.next_open}")
    print(f"next_close : {clock.next_close}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()