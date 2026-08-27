"""OCC option-symbol construction and parsing.

The OCC 21-character format is::

    AAPL  250117C00185000
    ^root ^yymmdd ^C/P ^strike * 1000, 8 digits, zero-padded

Alpaca (and most US brokers) accept the root without padding spaces, which is
what this module produces.  Round-tripping is unit-tested both ways because an
off-by-one in the strike encoding silently produces a *valid but wrong*
contract — the kind of bug that only shows up as a filled order at the wrong
strike.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from imperalx.data.schemas import OptionRight
from imperalx.errors import ContractNotFoundError

_OCC_RE = re.compile(
    r"^(?P<root>[A-Z]{1,6})(?P<yy>\d{2})(?P<mm>\d{2})(?P<dd>\d{2})(?P<cp>[CP])(?P<strike>\d{8})$"
)


@dataclass(frozen=True, slots=True)
class ParsedOCC:
    underlying: str
    expiration: date
    right: OptionRight
    strike: float

    @property
    def occ(self) -> str:
        return build_occ(self.underlying, self.expiration, self.right, self.strike)


def build_occ(underlying: str, expiration: date, right: OptionRight, strike: float) -> str:
    """Build an OCC symbol. Strikes are encoded in thousandths of a dollar."""
    if strike <= 0:
        raise ContractNotFoundError("strike must be positive", strike=strike)
    root = underlying.upper().strip()
    if not root.isalpha() or len(root) > 6:
        raise ContractNotFoundError("invalid underlying root", underlying=underlying)
    thousandths = int(round(strike * 1000))
    if thousandths >= 100_000_000:
        raise ContractNotFoundError("strike too large for OCC encoding", strike=strike)
    cp = "C" if right is OptionRight.CALL else "P"
    return f"{root}{expiration:%y%m%d}{cp}{thousandths:08d}"


def parse_occ(symbol: str) -> ParsedOCC:
    """Parse an OCC symbol. Raises rather than returning a partial result."""
    match = _OCC_RE.match(symbol.upper().replace(" ", ""))
    if not match:
        raise ContractNotFoundError("not a valid OCC option symbol", symbol=symbol)
    g = match.groupdict()
    try:
        expiration = date(2000 + int(g["yy"]), int(g["mm"]), int(g["dd"]))
    except ValueError as exc:
        raise ContractNotFoundError("invalid expiration in OCC symbol", symbol=symbol) from exc
    return ParsedOCC(
        underlying=g["root"],
        expiration=expiration,
        right=OptionRight.CALL if g["cp"] == "C" else OptionRight.PUT,
        strike=int(g["strike"]) / 1000.0,
    )


def is_option_symbol(symbol: str) -> bool:
    return bool(_OCC_RE.match(symbol.upper().replace(" ", "")))


def describe(symbol: str) -> str:
    """Human-readable contract description for logs and the dashboard."""
    p = parse_occ(symbol)
    return f"{p.underlying} {p.expiration:%d%b%y} {p.strike:g} {p.right.value.upper()}"


__all__ = ["ParsedOCC", "build_occ", "describe", "is_option_symbol", "parse_occ"]
