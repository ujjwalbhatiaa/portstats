import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import portstats as ps


def write_csv(rows):
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as fh:
        fh.write("date,close\n")
        for d, p in rows:
            fh.write(f"{d},{p}\n")
    return path


def series(start=100.0, growth=1.001, n=60):
    # Constant drift plus a deterministic wobble so returns are not constant
    # (zero-volatility series make the Sharpe ratio undefined).
    out, price = [], start
    for i in range(n):
        out.append((f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", price))
        price *= growth * (1.0 + 0.0007 * ((i % 3) - 1))
    return out


class TestCsvLoading(unittest.TestCase):
    def test_reads_and_sorts(self):
        path = write_csv([("2026-01-03", 30), ("2026-01-01", 10), ("2026-01-02", 20)])
        self.addCleanup(os.unlink, path)
        self.assertEqual(ps.read_price_csv(path),
                         [("2026-01-01", 10.0), ("2026-01-02", 20.0), ("2026-01-03", 30.0)])

    def test_duplicate_dates_rejected(self):
        path = write_csv([("2026-01-01", 10), ("2026-01-01", 11), ("2026-01-02", 12)])
        self.addCleanup(os.unlink, path)
        with self.assertRaises(ps.PortstatsError):
            ps.read_price_csv(path)

    def test_explicit_columns(self):
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as fh:
            fh.write("when,open,adj close\n2026-01-01,1,10\n2026-01-02,1,20\n2026-01-03,1,40\n")
        self.addCleanup(os.unlink, path)
        got = ps.read_price_csv(path, date_col="when", price_col="adj close")
        self.assertEqual(got[0], ("2026-01-01", 10.0))

    def test_non_positive_price_rejected(self):
        path = write_csv([("2026-01-01", 10), ("2026-01-02", 0), ("2026-01-03", 12)])
        self.addCleanup(os.unlink, path)
        with self.assertRaises(ps.PortstatsError):
            ps.read_price_csv(path)


class TestReturns(unittest.TestCase):
    def test_simple_returns(self):
        got = ps.simple_returns([100.0, 110.0, 99.0])
        self.assertAlmostEqual(got[0], 0.1)
        self.assertAlmostEqual(got[1], -0.1)

    def test_log_returns(self):
        got = ps.log_returns([1.0, math.e])
        self.assertAlmostEqual(got[0], 1.0)

    def test_total_return(self):
        self.assertAlmostEqual(ps.total_return([100.0, 50.0]), -0.5)

    def test_constant_growth_annualizes_to_growth(self):
        prices = [100.0 * 1.01 ** i for i in range(10)]  # 1% per period, 9 periods
        ann = ps.annualized_return(prices, periods=9)
        self.assertAlmostEqual(ann, 1.01 ** 9 - 1.0, places=9)


class TestRisk(unittest.TestCase):
    def test_volatility_of_constant_returns_is_zero(self):
        self.assertEqual(ps.annualized_volatility([0.01, 0.01, 0.01]), 0.0)

    def test_sharpe_needs_variance(self):
        with self.assertRaises(ps.PortstatsError):
            ps.sharpe_ratio([0.01, 0.01, 0.01])

    def test_sharpe_scales_with_sqrt_periods(self):
        rets = [0.02, -0.01, 0.03, -0.005, 0.015, 0.0, -0.02, 0.025]
        s1 = ps.sharpe_ratio(rets, periods=1)
        s252 = ps.sharpe_ratio(rets, periods=252)
        self.assertAlmostEqual(s252, s1 * math.sqrt(252), places=9)

    def test_risk_free_lowers_sharpe(self):
        rets = [0.02, -0.01, 0.03, -0.005, 0.015]
        self.assertLess(ps.sharpe_ratio(rets, risk_free=0.10),
                        ps.sharpe_ratio(rets, risk_free=0.0))

    def test_max_drawdown(self):
        s = [("d1", 100.0), ("d2", 120.0), ("d3", 60.0), ("d4", 110.0), ("d5", 55.0)]
        dd, peak, trough = ps.max_drawdown(s)
        self.assertAlmostEqual(dd, 55.0 / 120.0 - 1.0)
        self.assertEqual((peak, trough), ("d2", "d5"))

    def test_no_drawdown_for_monotone_series(self):
        s = [("d1", 1.0), ("d2", 2.0), ("d3", 3.0)]
        self.assertEqual(ps.max_drawdown(s)[0], 0.0)


class TestPairwise(unittest.TestCase):
    def test_beta_with_self_is_one(self):
        rets = [0.01, -0.02, 0.03, 0.005]
        self.assertAlmostEqual(ps.beta(rets, rets), 1.0)
        self.assertAlmostEqual(ps.correlation(rets, rets), 1.0)

    def test_inverse_series(self):
        rb = [0.01, -0.02, 0.03, -0.01]
        ra = [-x for x in rb]
        self.assertAlmostEqual(ps.beta(ra, rb), -1.0)
        self.assertAlmostEqual(ps.correlation(ra, rb), -1.0)

    def test_flat_benchmark_rejected(self):
        with self.assertRaises(ps.PortstatsError):
            ps.beta([0.01, 0.02, 0.03], [0.0, 0.0, 0.0])

    def test_align_uses_shared_dates(self):
        a = [("2026-01-01", 100.0), ("2026-01-02", 110.0), ("2026-01-03", 121.0), ("2026-01-04", 133.1)]
        b = [("2026-01-02", 50.0), ("2026-01-03", 55.0), ("2026-01-04", 60.5), ("2026-01-05", 66.0)]
        dates, ra, rb = ps.align(a, b)
        self.assertEqual(dates, ["2026-01-03", "2026-01-04"])
        self.assertAlmostEqual(ra[0], 0.1, places=9)
        self.assertAlmostEqual(rb[0], 0.1, places=9)


class TestCli(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = ps.main(argv)
        return code, buf.getvalue()

    def test_summary_json_roundtrip(self):
        s = series(growth=1.002, n=40)
        path = write_csv(s)
        self.addCleanup(os.unlink, path)
        code, out = self.run_cli(["summary", path, "--json"])
        self.assertEqual(code, 0)
        rep = json.loads(out)
        self.assertEqual(rep["observations"], 40)
        self.assertAlmostEqual(rep["total_return"], s[-1][1] / s[0][1] - 1.0, places=9)

    def test_compare_json(self):
        a = series(start=100.0, growth=1.001, n=40)
        b = [(d, p * 2.0) for d, p in a]  # identical shape, different level
        pa = write_csv(a)
        pb = write_csv(b)
        self.addCleanup(os.unlink, pa)
        self.addCleanup(os.unlink, pb)
        code, out = self.run_cli(["compare", pa, pb, "--json"])
        self.assertEqual(code, 0)
        rep = json.loads(out)
        self.assertAlmostEqual(rep["beta"], 1.0, places=9)
        self.assertAlmostEqual(rep["correlation"], 1.0, places=9)

    def test_bad_file_is_a_clean_error(self):
        buf = io.StringIO()
        import sys as _sys
        old = _sys.stderr
        _sys.stderr = buf
        try:
            code = ps.main(["summary", "/no/such/file.csv"])
        finally:
            _sys.stderr = old
        self.assertEqual(code, 2)
        self.assertIn("error", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
