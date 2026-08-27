"""SQLite-backed research store.

Holds three things the rest of the system needs to *remember* across runs:

``features``
    Point-in-time feature snapshots, keyed by ``(symbol, asof)``.  Written at
    decision time so a later research pass can reconstruct exactly what the
    system knew — the primary defence against accidentally evaluating a model on
    features it could not have had (spec §19).

``strategy_performance``
    Per-strategy, per-regime realised results.  This is what feeds the
    ``historical_performance`` term in the scorer.  Crucially the scorer reads
    it *shrunk toward a prior*, so a strategy with three lucky trades does not
    outrank one with two hundred.

``trades``
    The trade journal used by the feedback layer.

SQLite (not Postgres) is a deliberate choice: the research dataset is small,
single-writer, and must work on a teammate's laptop with no service running.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from imperalx.errors import DataError
from imperalx.logging import get_logger

log = get_logger("data.feature_store")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol       TEXT NOT NULL,
    asof         TEXT NOT NULL,
    run_id       TEXT,
    payload      TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    UNIQUE(symbol, asof, run_id)
);
CREATE INDEX IF NOT EXISTS idx_features_symbol_asof ON features(symbol, asof);

CREATE TABLE IF NOT EXISTS trades (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id          TEXT NOT NULL UNIQUE,
    run_id            TEXT,
    symbol            TEXT NOT NULL,
    strategy          TEXT NOT NULL,
    regime_label      TEXT,
    trend             TEXT,
    volatility_regime TEXT,
    market_condition  TEXT,
    event_regime      TEXT,
    entry_time        TEXT NOT NULL,
    exit_time         TEXT,
    contracts         INTEGER NOT NULL,
    entry_cost        REAL NOT NULL,
    exit_value        REAL,
    fees              REAL DEFAULT 0,
    pnl               REAL,
    max_loss          REAL,
    predicted_move    REAL,
    actual_move       REAL,
    predicted_iv      REAL,
    realized_vol      REAL,
    strategy_score    REAL,
    confidence        REAL,
    risk_approved     INTEGER,
    exit_reason       TEXT,
    payload           TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy);
CREATE INDEX IF NOT EXISTS idx_trades_regime ON trades(strategy, regime_label);

CREATE TABLE IF NOT EXISTS open_positions (
    position_id   TEXT PRIMARY KEY,
    symbol        TEXT NOT NULL,
    strategy      TEXT NOT NULL,
    session_id    TEXT,
    opened_at     TEXT NOT NULL,
    expiration    TEXT NOT NULL,
    contracts     INTEGER NOT NULL,
    payload       TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_open_positions_symbol ON open_positions(symbol);

CREATE TABLE IF NOT EXISTS session_state (
    key           TEXT PRIMARY KEY,
    value         TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decisions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT,
    symbol        TEXT NOT NULL,
    asof          TEXT NOT NULL,
    decision      TEXT NOT NULL,
    strategy      TEXT,
    score         REAL,
    reasons       TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_symbol ON decisions(symbol, asof);
"""


class FeatureStore:
    """Thin, typed wrapper over SQLite. Every method is safe to call concurrently
    from one process; cross-process writers are not supported (nor needed)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    @classmethod
    def in_memory(cls) -> FeatureStore:
        return cls(":memory:")

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except sqlite3.Error as exc:
            self._conn.rollback()
            raise DataError("feature store transaction failed", error=str(exc)) from exc

    # ---- features -------------------------------------------------------

    def write_features(
        self, symbol: str, asof: datetime, payload: dict[str, Any], run_id: str | None = None
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO features (symbol, asof, run_id, payload, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    symbol.upper(),
                    asof.isoformat(),
                    run_id,
                    json.dumps(payload, default=str),
                    datetime.now(tz=UTC).isoformat(),
                ),
            )

    def read_features(self, symbol: str, asof: datetime) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload FROM features WHERE symbol = ? AND asof = ? ORDER BY id DESC LIMIT 1",
            (symbol.upper(), asof.isoformat()),
        ).fetchone()
        return json.loads(row["payload"]) if row else None

    # ---- trades ---------------------------------------------------------

    def record_trade(self, record: dict[str, Any]) -> None:
        cols = [
            "trade_id",
            "run_id",
            "symbol",
            "strategy",
            "regime_label",
            "trend",
            "volatility_regime",
            "market_condition",
            "event_regime",
            "entry_time",
            "exit_time",
            "contracts",
            "entry_cost",
            "exit_value",
            "fees",
            "pnl",
            "max_loss",
            "predicted_move",
            "actual_move",
            "predicted_iv",
            "realized_vol",
            "strategy_score",
            "confidence",
            "risk_approved",
            "exit_reason",
            "payload",
        ]
        values = []
        for c in cols:
            v = record.get(c)
            if c == "payload" and v is not None and not isinstance(v, str):
                v = json.dumps(v, default=str)
            if isinstance(v, datetime):
                v = v.isoformat()
            if isinstance(v, bool):
                v = int(v)
            values.append(v)
        placeholders = ", ".join("?" for _ in cols)
        with self._tx() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO trades ({', '.join(cols)}) VALUES ({placeholders})",
                values,
            )

    def record_decision(
        self,
        symbol: str,
        asof: datetime,
        decision: str,
        strategy: str | None = None,
        score: float | None = None,
        reasons: list[str] | None = None,
        run_id: str | None = None,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO decisions (run_id, symbol, asof, decision, strategy, score, reasons, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    symbol.upper(),
                    asof.isoformat(),
                    decision,
                    strategy,
                    score,
                    json.dumps(reasons or []),
                    datetime.now(tz=UTC).isoformat(),
                ),
            )

    # ---- open positions -------------------------------------------------
    #
    # A paper session that forgets its positions on restart is worse than one
    # that never opened them: the risk engine would size the next trade against
    # a portfolio it believes is empty. These four methods are what make the
    # session restartable.

    def save_position(
        self, position_id: str, payload: dict[str, Any], session_id: str = ""
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO open_positions "
                "(position_id, symbol, strategy, session_id, opened_at, expiration, "
                " contracts, payload, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    position_id,
                    str(payload.get("symbol", "")),
                    str(payload.get("strategy", "")),
                    session_id,
                    str(payload.get("entry_time", "")),
                    str(payload.get("expiration", "")),
                    int(payload.get("contracts", 0) or 0),
                    json.dumps(payload, default=str),
                    datetime.now(tz=UTC).isoformat(),
                ),
            )

    def load_positions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT payload FROM open_positions ORDER BY opened_at"
        ).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    def remove_position(self, position_id: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM open_positions WHERE position_id = ?", (position_id,))

    def clear_positions(self) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM open_positions")

    # ---- session key/value ----------------------------------------------

    def set_state(self, key: str, value: Any) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO session_state (key, value, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, default=str), datetime.now(tz=UTC).isoformat()),
            )

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self._conn.execute("SELECT value FROM session_state WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    # ---- strategy statistics -------------------------------------------

    def strategy_stats(
        self, strategy: str, regime_label: str | None = None
    ) -> dict[str, float | int]:
        """Realised statistics for a strategy, optionally within one regime."""
        sql = (
            "SELECT COUNT(*) AS n, "
            "  SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins, "
            "  AVG(pnl) AS avg_pnl, "
            "  SUM(CASE WHEN pnl > 0 THEN pnl ELSE 0 END) AS gross_win, "
            "  SUM(CASE WHEN pnl < 0 THEN -pnl ELSE 0 END) AS gross_loss "
            "FROM trades WHERE strategy = ? AND pnl IS NOT NULL"
        )
        params: list[Any] = [strategy]
        if regime_label:
            sql += " AND regime_label = ?"
            params.append(regime_label)
        row = self._conn.execute(sql, params).fetchone()
        n = int(row["n"] or 0)
        wins = int(row["wins"] or 0)
        gross_win = float(row["gross_win"] or 0.0)
        gross_loss = float(row["gross_loss"] or 0.0)
        return {
            "trades": n,
            "wins": wins,
            "win_rate": (wins / n) if n else 0.0,
            "avg_pnl": float(row["avg_pnl"] or 0.0),
            "gross_win": gross_win,
            "gross_loss": gross_loss,
            "profit_factor": (gross_win / gross_loss)
            if gross_loss > 0
            else (float("inf") if gross_win > 0 else 0.0),
        }

    def historical_score(
        self,
        strategy: str,
        regime_label: str | None,
        prior_weight: float,
        prior_mean: float,
    ) -> tuple[float, int]:
        """Shrunk 0..1 historical score plus the sample size behind it.

        ``score = (n * win_rate + w * prior) / (n + w)``.  With no history the
        score *is* the prior — which is the honest answer, and keeps a brand-new
        strategy from being either rewarded or punished for having no evidence.
        """
        stats = self.strategy_stats(strategy, regime_label)
        n = int(stats["trades"])
        if n == 0 and regime_label:
            stats = self.strategy_stats(strategy, None)  # fall back to all-regime
            n = int(stats["trades"])
        win_rate = float(stats["win_rate"])
        score = (n * win_rate + prior_weight * prior_mean) / (n + prior_weight)
        return min(1.0, max(0.0, score)), n

    def all_trades(self, strategy: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM trades"
        params: list[Any] = []
        if strategy:
            sql += " WHERE strategy = ?"
            params.append(strategy)
        sql += " ORDER BY entry_time"
        return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def all_decisions(self, limit: int = 500) -> list[dict[str, Any]]:
        """Recorded decisions, newest first — including the ones that did not trade.

        NO_TRADE rows are stored with the same weight as trades. A journal that
        only recorded the days the system acted would make it look far more
        decisive than it is.
        """
        rows = self._conn.execute(
            "SELECT symbol, asof, decision, strategy, score, reasons "
            "FROM decisions ORDER BY asof DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]

    def regime_breakdown(self, strategy: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT regime_label, COUNT(*) AS n, AVG(pnl) AS avg_pnl, "
            "SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS win_rate, "
            "SUM(pnl) AS total_pnl "
            "FROM trades WHERE strategy = ? AND pnl IS NOT NULL "
            "GROUP BY regime_label ORDER BY n DESC",
            (strategy,),
        ).fetchall()
        return [dict(r) for r in rows]

    def clear(self) -> None:
        with self._tx() as conn:
            for table in ("features", "trades", "decisions", "open_positions", "session_state"):
                conn.execute(f"DELETE FROM {table}")  # noqa: S608 - fixed table names

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> FeatureStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = ["FeatureStore"]
