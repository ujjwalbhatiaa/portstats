"""portstats: portfolio statistics from plain CSV price data.

Point it at a CSV of daily closing prices and it reports the numbers a
portfolio review actually uses:

- total and annualized return
- annualized volatility
- Sharpe ratio (configurable risk-free rate)
- maximum drawdown, with the peak and trough dates
- beta and correlation against a benchmark series

Everything is standard library only and deterministic: no numpy, no pandas,
no network access. Dates are kept as ISO strings and series are aligned on
the dates they share before anything pair-wise is computed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys

TRADING_DAYS = 252


class PortstatsError(Exception):
    """Raised for bad input data or invalid arguments."""


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _looks_like_date(value):
    """True for values like 2026-01-31 or 01/31/2026."""
    v = value.strip()
    if len(v) < 8 or len(v) > 10:
        return False
    digits = sum(c.isdigit() for c in v)
    return digits >= 6 and any(c in "-/" for c in v)


def read_price_csv(path, date_col=None, price_col=None):
    """Read a CSV into a sorted list of (date_string, price) pairs.

    Columns are chosen explicitly with --date-col/--price-col, or detected:
    the date column is the first whose values look like dates, and the price
    column prefers 'close'/'adj close'/'price', else the first numeric column
    that is not the date column.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    if len(rows) < 3:
        raise PortstatsError("need a header row and at least two data rows")
    header = [h.strip() for h in rows[0]]
    data = rows[1:]

    def col_index(name):
        for i, h in enumerate(header):
            if h.lower() == name.lower():
                return i
        raise PortstatsError(f"no column named {name!r} (have: {', '.join(header)})")

    if date_col is not None:
        di = col_index(date_col)
    else:
        di = next((i for i in range(len(header))
                   if all(_looks_like_date(r[i]) for r in data[:5] if i < len(r))), None)
        if di is None:
            raise PortstatsError("could not find a date column; pass --date-col")

    if price_col is not None:
        pi = col_index(price_col)
    else:
        preferred = {"close", "adj close", "adjclose", "price", "last"}
        pi = next((i for i, h in enumerate(header) if h.lower() in preferred), None)
        if pi is None:
            def numeric(i):
                try:
                    for r in data[:5]:
                        float(r[i])
                    return i != di
                except (ValueError, IndexError):
                    return False
            pi = next((i for i in range(len(header)) if numeric(i)), None)
        if pi is None:
            raise PortstatsError("could not find a numeric price column; pass --price-col")

    out = []
    for lineno, r in enumerate(data, start=2):
        try:
            price = float(r[pi].replace(",", ""))
        except (ValueError, IndexError):
            raise PortstatsError(f"line {lineno}: bad price {r[pi] if pi < len(r) else ''!r}")
        if price <= 0:
            raise PortstatsError(f"line {lineno}: price must be positive, got {price}")
        out.append((r[di].strip(), price))
    out.sort(key=lambda t: t[0])
    if any(db <= da for (da, _), (db, _) in zip(out, out[1:])):
        raise PortstatsError("duplicate dates in input")
    return out


# ---------------------------------------------------------------------------
# Statistics (all plain functions on lists, easy to test)
# ---------------------------------------------------------------------------

def simple_returns(prices):
    """Period-over-period simple returns; len(result) == len(prices) - 1."""
    return [b / a - 1.0 for a, b in zip(prices, prices[1:])]


def log_returns(prices):
    return [math.log(b / a) for a, b in zip(prices, prices[1:])]


def total_return(prices):
    return prices[-1] / prices[0] - 1.0


def annualized_return(prices, periods=TRADING_DAYS):
    """Compound annual growth from the observed per-period growth."""
    n = len(prices) - 1
    if n < 1:
        raise PortstatsError("need at least two prices")
    growth = prices[-1] / prices[0]
    return growth ** (periods / n) - 1.0


def annualized_volatility(rets, periods=TRADING_DAYS):
    if len(rets) < 2:
        raise PortstatsError("need at least three prices for volatility")
    return statistics.stdev(rets) * math.sqrt(periods)


def sharpe_ratio(rets, periods=TRADING_DAYS, risk_free=0.0):
    """Annualized Sharpe from per-period returns and an annual risk-free rate."""
    if len(rets) < 2:
        raise PortstatsError("need at least three prices for a Sharpe ratio")
    rf_period = (1.0 + risk_free) ** (1.0 / periods) - 1.0
    excess = [r - rf_period for r in rets]
    sd = statistics.stdev(excess)
    if sd == 0.0:
        raise PortstatsError("returns have zero volatility; Sharpe is undefined")
    return statistics.mean(excess) / sd * math.sqrt(periods)


def max_drawdown(series):
    """Worst peak-to-trough decline as (drawdown, peak_date, trough_date).

    Drawdown is negative (e.g. -0.25 for a 25% loss from the peak).
    """
    peak_date, peak_price = series[0]
    worst = (0.0, series[0][0], series[0][0])
    for date, price in series:
        if price > peak_price:
            peak_date, peak_price = date, price
        dd = price / peak_price - 1.0
        if dd < worst[0]:
            worst = (dd, peak_date, date)
    return worst


def align(series_a, series_b):
    """Pair prices on shared dates, then return paired return lists.

    Returns (dates, returns_a, returns_b) where dates has one entry per
    return pair (the later date of each pair).
    """
    a = dict(series_a)
    b = dict(series_b)
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        raise PortstatsError("series share fewer than three dates")
    pa = [a[d] for d in common]
    pb = [b[d] for d in common]
    return common[1:], simple_returns(pa), simple_returns(pb)


def _check_pair(ra, rb):
    if len(ra) != len(rb):
        raise PortstatsError("return series have different lengths")
    if len(ra) < 2:
        raise PortstatsError("need at least two paired returns")


def beta(ra, rb):
    """Beta of a against b: cov(a, b) / var(b)."""
    _check_pair(ra, rb)
    mb = statistics.mean(rb)
    var_b = sum((x - mb) ** 2 for x in rb)
    if var_b == 0.0:
        raise PortstatsError("benchmark has zero variance; beta is undefined")
    ma = statistics.mean(ra)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / var_b


def correlation(ra, rb):
    """Pearson correlation between two return series."""
    _check_pair(ra, rb)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    da = [x - ma for x in ra]
    db = [y - mb for y in rb]
    denom = math.sqrt(sum(x * x for x in da) * sum(y * y for y in db))
    if denom == 0.0:
        raise PortstatsError("a series has zero variance; correlation is undefined")
    return sum(x * y for x, y in zip(da, db)) / denom


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summary(series, periods=TRADING_DAYS, risk_free=0.0):
    prices = [p for _, p in series]
    rets = simple_returns(prices)
    dd, dd_peak, dd_trough = max_drawdown(series)
    rep = {
        "observations": len(prices),
        "first_date": series[0][0],
        "last_date": series[-1][0],
        "first_price": prices[0],
        "last_price": prices[-1],
        "total_return": total_return(prices),
        "annualized_return": annualized_return(prices, periods),
        "annualized_volatility": annualized_volatility(rets, periods),
        "sharpe": sharpe_ratio(rets, periods, risk_free),
        "max_drawdown": dd,
        "max_drawdown_peak": dd_peak,
        "max_drawdown_trough": dd_trough,
    }
    return rep


def _pct(x):
    return f"{x * 100:,.2f}%"


def print_summary(rep):
    rows = [
        ("Window", f"{rep['first_date']} -> {rep['last_date']} ({rep['observations']} obs)"),
        ("Price", f"{rep['first_price']:,.2f} -> {rep['last_price']:,.2f}"),
        ("Total return", _pct(rep["total_return"])),
        ("Annualized return", _pct(rep["annualized_return"])),
        ("Annualized volatility", _pct(rep["annualized_volatility"])),
        ("Sharpe ratio", f"{rep['sharpe']:,.2f}"),
        ("Max drawdown", f"{_pct(rep['max_drawdown'])} "
         f"({rep['max_drawdown_peak']} -> {rep['max_drawdown_trough']})"),
    ]
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}}  {v}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_common(p):
    p.add_argument("--date-col", help="name of the date column (auto-detected by default)")
    p.add_argument("--price-col", help="name of the price column (auto-detected by default)")
    p.add_argument("--periods", type=int, default=TRADING_DAYS,
                   help="periods per year for annualization (default %(default)s)")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON")


def build_parser():
    ap = argparse.ArgumentParser(
        prog="portstats",
        description="Portfolio statistics from plain CSV price data. Stdlib only.")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("summary", help="return, volatility, Sharpe and max drawdown for one series")
    s.add_argument("csv", help="CSV file with a date column and a price column")
    s.add_argument("--risk-free", type=float, default=0.0,
                   help="annual risk-free rate for the Sharpe ratio (default 0)")
    _add_common(s)

    c = sub.add_parser("compare", help="beta and correlation of a series against a benchmark")
    c.add_argument("csv", help="CSV of the series being measured")
    c.add_argument("benchmark", help="CSV of the benchmark series")
    _add_common(c)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "summary":
            series = read_price_csv(args.csv, args.date_col, args.price_col)
            rep = summary(series, args.periods, args.risk_free)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                print_summary(rep)
        else:
            a = read_price_csv(args.csv, args.date_col, args.price_col)
            b = read_price_csv(args.benchmark, args.date_col, args.price_col)
            dates, ra, rb = align(a, b)
            rep = {
                "paired_observations": len(dates),
                "window": [dates[0], dates[-1]],
                "beta": beta(ra, rb),
                "correlation": correlation(ra, rb),
            }
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                print(f"Paired window   {rep['window'][0]} -> {rep['window'][1]} "
                      f"({rep['paired_observations']} obs)")
                print(f"Beta            {rep['beta']:,.3f}")
                print(f"Correlation     {rep['correlation']:,.3f}")
        return 0
    except (PortstatsError, OSError) as exc:
        print(f"portstats: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
