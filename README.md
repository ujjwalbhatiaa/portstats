# portstats

Portfolio statistics from plain CSV price data. Point it at a CSV of closing
prices and it reports the numbers a portfolio review actually uses: total and
annualized return, annualized volatility, Sharpe ratio, maximum drawdown
(with the peak and trough dates), and beta and correlation against a
benchmark.

Pure Python, standard library only. No numpy, no pandas, no network access.
Deterministic: series are aligned on the dates they share before anything
pair-wise is computed.

## Install

```sh
git clone https://github.com/ujjwalbhatiaa/portstats.git
cd portstats
```

No dependencies. Python 3.8+.

## Input format

A CSV with a header row, one date column and one price column:

```csv
date,close
2026-01-01,100.00
2026-01-02,101.25
2026-01-03,99.80
```

Columns are auto-detected (a column whose values look like dates, then a
`close` / `adj close` / `price` column, else the first other numeric
column). Override with `--date-col` and `--price-col`. Rows may be in any
order; they are sorted by date. Duplicate dates and non-positive prices are
rejected with a clear error.

## Usage

Summary statistics for one series:

```sh
python3 portstats.py summary prices.csv
python3 portstats.py summary prices.csv --risk-free 0.03 --json
```

```
Window                 2026-01-01 -> 2026-04-30 (120 obs)
Price                  100.00 -> 103.43
Total return           3.43%
Annualized return      7.40%
Annualized volatility  16.78%
Sharpe ratio           0.33
Max drawdown           -10.76% (2026-01-17 -> 2026-03-18)
```

Beta and correlation against a benchmark (returns are paired on shared
dates):

```sh
python3 portstats.py compare portfolio.csv benchmark.csv
```

```
Paired window   2026-01-02 -> 2026-04-30 (119 obs)
Beta            1.000
Correlation     1.000
```

Options:

- `--periods N` — periods per year for annualization (default 252 trading
  days; use 12 for monthly data, 365 for calendar-daily data)
- `--risk-free R` — annual risk-free rate for the Sharpe ratio (default 0)
- `--json` — machine-readable output for piping into other tools
- `--date-col`, `--price-col` — explicit column names

An `example_prices.csv` (synthetic, seeded) is included so the commands
above run out of the box.

## Library use

Every statistic is a plain function on lists, so the module doubles as a
small library:

```python
import portstats as ps

series = ps.read_price_csv("prices.csv")
prices = [p for _, p in series]
rets = ps.simple_returns(prices)

ps.annualized_volatility(rets)          # 0.1678...
dd, peak, trough = ps.max_drawdown(series)
```

## Design notes

- **Annualization** compounds the observed per-period growth
  (`growth ** (periods / n) - 1`) rather than multiplying a mean return, so
  the figure is exact for the data you have.
- **Sharpe** converts the annual risk-free rate to a per-period rate before
  subtracting, and refuses to divide by a zero-volatility series.
- **Beta/correlation** align the two price series on shared dates first, so
  holidays and missing rows in one series cannot skew the pair.
- Errors are reported as `portstats: error: ...` on stderr with exit code
  2, never as tracebacks.

## Tests

```sh
python3 -m unittest -v test_portstats
```

21 tests covering CSV loading and validation, return math, risk statistics,
pairwise alignment, and the CLI (including JSON round-trips).

## License

MIT — see [LICENSE](LICENSE).
