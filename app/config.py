"""Application configuration and the initial NSE watchlist."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class Stock:
    """A stock that can be selected in the research dashboard."""

    symbol: str
    ticker: str
    sector: str


WATCHLIST: Tuple[Stock, ...] = (
    Stock("RELIANCE", "RELIANCE.NS", "Energy / Conglomerate"),
    Stock("HDFCBANK", "HDFCBANK.NS", "Banking"),
    Stock("ICICIBANK", "ICICIBANK.NS", "Banking"),
    Stock("INFY", "INFY.NS", "Information Technology"),
    Stock("TCS", "TCS.NS", "Information Technology"),
    Stock("LT", "LT.NS", "Capital Goods"),
    Stock("ITC", "ITC.NS", "Consumer Staples"),
    Stock("SBIN", "SBIN.NS", "Banking"),
    Stock("BHARTIARTL", "BHARTIARTL.NS", "Telecommunications"),
    Stock("AXISBANK", "AXISBANK.NS", "Banking"),
    Stock("KOTAKBANK", "KOTAKBANK.NS", "Banking"),
    Stock("HINDUNILVR", "HINDUNILVR.NS", "Consumer Staples"),
    Stock("M&M", "M&M.NS", "Automobiles"),
    Stock("MARUTI", "MARUTI.NS", "Automobiles"),
    Stock("SUNPHARMA", "SUNPHARMA.NS", "Pharmaceuticals"),
    Stock("TITAN", "TITAN.NS", "Consumer Discretionary"),
    Stock("ADANIENT", "ADANIENT.NS", "Conglomerate"),
    Stock("BAJFINANCE", "BAJFINANCE.NS", "Financial Services"),
    Stock("NTPC", "NTPC.NS", "Utilities"),
    Stock("ONGC", "ONGC.NS", "Energy"),
)

WATCHLIST_BY_TICKER: Dict[str, Stock] = {stock.ticker: stock for stock in WATCHLIST}
DEFAULT_PERIOD = "2y"
DATA_CACHE_TTL_SECONDS = 15 * 60
TRADING_DAYS_PER_YEAR = 252
