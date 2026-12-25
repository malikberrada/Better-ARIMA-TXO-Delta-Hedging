"""Better-ARIMA. Experimental pricing and delta-hedging research toolkit."""

from .api import fit_ssvi, forecast_book, price_on_date
from .backend import Engine
from .dynamics import martingale
from .experiment import run
from .hedge_study import hedge_book, hedge_study
from .projection import project_calls
from .surface import audit, price

__version__ = "1.1.0"
__all__ = [
    "Engine",
    "audit",
    "fit_ssvi",
    "forecast_book",
    "hedge_book",
    "hedge_study",
    "martingale",
    "price",
    "price_on_date",
    "project_calls",
    "run",
]
