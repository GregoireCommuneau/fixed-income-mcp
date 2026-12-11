"""
Tests for RiskEngine — professional risk metrics.
Tests: VaR (historical, parametric, Cornish-Fisher), EWMA vol,
       geometric Sharpe, stress tests, PCA scenarios.
"""

import numpy as np
import pandas as pd
import pytest

from macro_quant.analytics.risk import (
    MACRO_SCENARIOS,
    PositionRisk,
    RiskEngine,
    interpolate_curve_shock,
    tenor_to_years,
)


@pytest.fixture
def engine():
    return RiskEngine(risk_free_rate=0.05)


@pytest.fixture
def sample_returns():
    np.random.seed(42)
    return pd.Series(np.random.normal(0.0005, 0.01, 252))


class TestStressTest:
    def test_default_scenarios(self, engine):
        results = engine.stress_test(portfolio_dv01=-50.0, portfolio_value=100_000)
        assert len(results) == 6
        assert "Fed hike +25bp" in results
        assert "Crisis +200bp" in results

    def test_custom_scenarios(self, engine):
        custom = {"Rate shock +100bp": 100, "Rally -75bp": -75}
        results = engine.stress_test(-50.0, 100_000, scenarios=custom)
        assert len(results) == 2
        assert "Rate shock +100bp" in results

    def test_pnl_direction(self, engine):
        """Negative DV01 (long bonds) should lose money on rate hikes."""
        results = engine.stress_test(portfolio_dv01=-50.0, portfolio_value=100_000)
        assert results["Fed hike +25bp"]["pnl_usd"] < 0

    def test_pnl_proportional(self, engine):
        r = engine.stress_test(-100.0, 100_000)
        pnl_25 = r["Fed hike +25bp"]["pnl_usd"]
        pnl_50 = r["Fed hike +50bp"]["pnl_usd"]
        assert abs(pnl_50 - 2 * pnl_25) < 1


class TestVolatility:
    def test_annualized(self, engine, sample_returns):
        vol = engine.volatility(sample_returns, annualize=True)
        assert 0.05 < vol < 0.5

    def test_not_annualized(self, engine, sample_returns):
        vol_daily = engine.volatility(sample_returns, annualize=False)
        vol_annual = engine.volatility(sample_returns, annualize=True)
        assert vol_annual > vol_daily

    def test_ewma_volatility(self, engine, sample_returns):
        """EWMA vol should be positive and in a reasonable range."""
        ewma_vol = engine.ewma_volatility(sample_returns, annualize=True)
        assert 0.01 < ewma_vol < 1.0

    def test_ewma_reacts_to_recent(self, engine):
        """EWMA should give higher vol when recent returns are more volatile."""
        np.random.seed(42)
        calm = np.random.normal(0, 0.005, 200)
        volatile = np.random.normal(0, 0.03, 52)
        returns = pd.Series(np.concatenate([calm, volatile]))
        ewma_vol = engine.ewma_volatility(returns, annualize=False)
        flat_vol = float(returns.std())
        # EWMA should be higher than flat vol because recent period is volatile
        assert ewma_vol > flat_vol


class TestVaR:
    def test_historical_var(self, engine, sample_returns):
        var = engine.var_historical(sample_returns, 100_000, confidence=0.95)
        assert var.var_pct > 0
        assert var.var_usd > 0
        assert var.method == "historical"

    def test_parametric_var(self, engine, sample_returns):
        var = engine.var_parametric(sample_returns, 100_000, confidence=0.95)
        assert var.var_pct > 0
        assert var.method == "parametric"

    def test_cornish_fisher_var(self, engine, sample_returns):
        """CF VaR should adjust for non-normality."""
        var_cf = engine.var_cornish_fisher(sample_returns, 100_000, confidence=0.95)
        assert var_cf.var_pct > 0
        assert var_cf.method == "cornish_fisher"
        assert var_cf.cvar_pct is not None

    def test_cornish_fisher_vs_parametric(self, engine):
        """With skewed returns, CF VaR should differ from parametric."""
        np.random.seed(42)
        # Create negatively skewed returns (fat left tail)
        normal = np.random.normal(0.0005, 0.01, 500)
        crashes = np.random.normal(-0.05, 0.02, 20)
        # permutation() returns a shuffled COPY (does not modify the original),
        # unlike shuffle() which writes in place and fails on a read-only
        # array (numpy >= 2 / pandas >= 3).
        shuffled = np.random.permutation(np.concatenate([normal, crashes]))
        returns = pd.Series(shuffled)

        var_param = engine.var_parametric(returns, 100_000, confidence=0.99)
        var_cf = engine.var_cornish_fisher(returns, 100_000, confidence=0.99)
        # CF should generally capture more tail risk for skewed distributions
        assert var_cf.var_pct != var_param.var_pct

    def test_higher_confidence_higher_var(self, engine, sample_returns):
        var_95 = engine.var_historical(sample_returns, 100_000, confidence=0.95)
        var_99 = engine.var_historical(sample_returns, 100_000, confidence=0.99)
        assert var_99.var_pct > var_95.var_pct


class TestGeometricSharpe:
    def test_geometric_annualization(self, engine, sample_returns):
        """Annualized return is the realised compound growth rate."""
        metrics = engine.compute_risk_metrics(sample_returns, 100_000)
        expected = float((1 + sample_returns).prod()) ** (252 / len(sample_returns)) - 1
        assert metrics.annualized_return == pytest.approx(expected, abs=1e-12)

    def test_volatility_drag(self, engine):
        """
        Compounding the mean daily return ignores volatility drag. With 2% daily
        vol the drag is about 0.02^2 / 2 * 252 = 5% a year, so the realised
        geometric return must sit well below (1 + mean)^252 - 1.
        """
        rng = np.random.default_rng(0)
        returns = pd.Series(rng.normal(0.0005, 0.02, 2520))
        geo = engine.annualized_geometric_return(returns)
        compounded_mean = (1 + float(returns.mean())) ** 252 - 1
        assert compounded_mean - geo > 0.03

    def test_sequence_up_down_loses_money(self, engine):
        """+10% then -10% is a loss: the arithmetic mean (0) would say flat."""
        returns = pd.Series([0.10, -0.10] * 126)
        assert engine.annualized_geometric_return(returns) < 0

    def test_total_loss(self, engine):
        assert engine.annualized_geometric_return(pd.Series([0.01, -1.0, 0.02])) == -1.0

    def test_sharpe_with_ewma(self, engine, sample_returns):
        """Risk metrics should include EWMA vol."""
        metrics = engine.compute_risk_metrics(sample_returns, 100_000)
        assert metrics.annualized_volatility_ewma is not None
        assert metrics.annualized_volatility_ewma > 0


class TestStressTestV2:
    """Tests for multi-factor stress test: rate + spread + convexity."""

    @pytest.fixture
    def treasury_position(self):
        return PositionRisk(
            ticker="TLT", market_value=17_425, dv01=-29.62,
            spread_dv01=0.0, risk_category="treasury",
            convexity_dollar=0.5 * 350 * 17_425,
        )

    @pytest.fixture
    def hy_position(self):
        return PositionRisk(
            ticker="HYG", market_value=12_046, dv01=-4.58,
            spread_dv01=-4.22, risk_category="hy",
            convexity_dollar=0.5 * 20 * 12_046,
        )

    @pytest.fixture
    def ig_position(self):
        return PositionRisk(
            ticker="LQD", market_value=21_953, dv01=-18.66,
            spread_dv01=-17.99, risk_category="ig",
            convexity_dollar=0.5 * 100 * 21_953,
        )

    def test_default_scenarios(self, engine, treasury_position, hy_position):
        results = engine.stress_test_v2(
            [treasury_position, hy_position], portfolio_value=30_000,
        )
        assert len(results) == len(MACRO_SCENARIOS)
        assert "Recession" in results
        assert "Credit Crunch" in results

    def test_treasury_has_no_spread_pnl(self, engine, treasury_position):
        results = engine.stress_test_v2(
            [treasury_position], portfolio_value=17_425,
        )
        for data in results.values():
            assert data["pnl_spread"] == 0

    def test_recession_treasury_gains(self, engine, treasury_position):
        results = engine.stress_test_v2(
            [treasury_position], portfolio_value=17_425,
        )
        assert results["Recession"]["pnl_rate"] > 0

    def test_recession_hy_loses(self, engine, hy_position):
        results = engine.stress_test_v2(
            [hy_position], portfolio_value=12_046,
        )
        assert results["Recession"]["pnl_rate"] > 0
        assert results["Recession"]["pnl_spread"] < 0
        assert results["Recession"]["pnl_usd"] < 0

    def test_convexity_always_positive(self, engine, treasury_position):
        results = engine.stress_test_v2(
            [treasury_position], portfolio_value=17_425,
        )
        for data in results.values():
            assert data["pnl_convexity"] >= 0

    def test_decomposition_sums_to_total(self, engine, treasury_position, hy_position, ig_position):
        results = engine.stress_test_v2(
            [treasury_position, hy_position, ig_position], portfolio_value=50_000,
        )
        for data in results.values():
            decomposed = data["pnl_rate"] + data["pnl_spread"] + data.get("pnl_breakeven", 0) + data["pnl_convexity"]
            assert abs(data["pnl_usd"] - decomposed) <= 1

    def test_tips_breakeven_offsets_rate_loss(self, engine):
        """Rising breakeven should benefit TIPS, offsetting part of nominal rate loss."""
        tips_pos = PositionRisk(
            ticker="TIP", market_value=16_600, dv01=-11.3,
            spread_dv01=0.0, risk_category="tips",
            convexity_dollar=0.5 * 60 * 16_600,
        )
        # Inflation scenario: rates up +80bp, breakeven up +60bp → real rate only +20bp
        scenario = {
            "Inflation": {
                "rates_bps": 80, "ig_spread_bps": 0, "hy_spread_bps": 0,
                "em_spread_bps": 0, "breakeven_bps": 60,
            },
        }
        results = engine.stress_test_v2([tips_pos], portfolio_value=16_600, scenarios=scenario)
        data = results["Inflation"]
        # Rate loss from nominal shock
        assert data["pnl_rate"] < 0
        # Breakeven gain should partially offset
        assert data["pnl_breakeven"] > 0
        # Net loss should be much smaller than rate-only loss
        assert abs(data["pnl_usd"]) < abs(data["pnl_rate"])

    def test_tips_breakeven_zero_when_no_tips(self, engine, treasury_position, hy_position):
        """Breakeven P&L should be zero for non-TIPS positions."""
        results = engine.stress_test_v2(
            [treasury_position, hy_position], portfolio_value=30_000,
        )
        for data in results.values():
            assert data["pnl_breakeven"] == 0

    def test_custom_scenarios(self, engine, treasury_position):
        custom = {
            "My shock": {"rates_bps": 100, "ig_spread_bps": 0, "hy_spread_bps": 0, "em_spread_bps": 0},
        }
        results = engine.stress_test_v2(
            [treasury_position], portfolio_value=17_425, scenarios=custom,
        )
        assert len(results) == 1
        assert "My shock" in results


class TestPCAScenarios:
    def test_pca_with_synthetic_data(self, engine):
        """PCA should decompose curve changes into level/slope/curvature."""
        np.random.seed(42)
        n_days = 252
        # Synthetic: mostly parallel shifts + some steepening
        level = np.random.normal(0, 0.02, n_days)
        slope = np.random.normal(0, 0.01, n_days)
        data = pd.DataFrame({
            "2Y": 0.04 + np.cumsum(level - 0.5 * slope),
            "5Y": 0.042 + np.cumsum(level),
            "10Y": 0.045 + np.cumsum(level + 0.3 * slope),
            "30Y": 0.048 + np.cumsum(level + 0.5 * slope),
        })
        scenarios = RiskEngine.pca_curve_scenarios(data)
        assert len(scenarios) == 6  # 3 PCs × 2 directions
        assert "Level (PC1) +2σ" in scenarios
        assert "Slope (PC2) +2σ" in scenarios


class TestMaxDrawdown:
    def test_negative_drawdown(self, engine, sample_returns):
        mdd = engine.max_drawdown(sample_returns)
        assert mdd <= 0

    def test_full_metrics(self, engine, sample_returns):
        metrics = engine.compute_risk_metrics(sample_returns, 100_000)
        assert metrics.annualized_volatility > 0
        assert metrics.max_drawdown <= 0
        assert metrics.var_95 is not None
        assert metrics.var_95_cf is not None  # Cornish-Fisher VaR included


class TestCurveShocks:
    """Non-parallel scenarios (_curve_shocks) applied at each position's curve location."""

    STEEPENER = {
        "rates_bps": 0, "ig_spread_bps": 0, "hy_spread_bps": 0, "em_spread_bps": 0,
        "breakeven_bps": 0,
        "_curve_shocks": {"2Y": -50.0, "10Y": 0.0, "30Y": 50.0},
    }

    @staticmethod
    def _treasury(ticker, dv01, tenor=None, krd=None):
        return PositionRisk(
            ticker=ticker, market_value=100_000, dv01=dv01, spread_dv01=0.0,
            risk_category="treasury", convexity_dollar=0.0,
            rate_tenor=tenor, key_rate_dv01=krd,
        )

    def test_tenor_parsing(self):
        assert tenor_to_years("6M") == 0.5
        assert tenor_to_years("1M") == pytest.approx(1 / 12)
        assert tenor_to_years("10Y") == 10.0
        assert tenor_to_years(7) == 7.0
        with pytest.raises(ValueError):
            tenor_to_years("ten years")

    def test_interpolation_is_linear_and_flat_at_ends(self):
        curve = {"2Y": -50.0, "10Y": 0.0, "30Y": 50.0}
        assert interpolate_curve_shock(curve, 6.0) == pytest.approx(-25.0)
        assert interpolate_curve_shock(curve, 20.0) == pytest.approx(25.0)
        assert interpolate_curve_shock(curve, 0.5) == -50.0
        assert interpolate_curve_shock(curve, 40.0) == 50.0

    def test_steepener_hits_long_and_short_end_differently(self, engine):
        """
        A steepener has a zero average shock: the old parallel treatment gave 0 P&L.
        Applied at each position's duration, the long bond loses and the short one gains.
        """
        long_bond = self._treasury("TLT", dv01=-170.0, tenor=17.0)
        short_bond = self._treasury("SHY", dv01=-19.0, tenor=1.9)
        res = engine.stress_test_v2([long_bond, short_bond], 200_000, {"Steepener": self.STEEPENER})
        steep = res["Steepener"]
        expected = -170.0 * 17.5 + -19.0 * -50.0  # TLT at 17y: 7/20 of +50bp; SHY at 1.9y: -50bp (flat)
        assert steep["pnl_rate"] == pytest.approx(expected, abs=1)
        long_only = engine.stress_test_v2([long_bond], 100_000, {"S": self.STEEPENER})["S"]
        short_only = engine.stress_test_v2([short_bond], 100_000, {"S": self.STEEPENER})["S"]
        assert long_only["pnl_usd"] < 0 < short_only["pnl_usd"]

    def test_flat_curve_shock_matches_parallel(self, engine):
        pos = self._treasury("IEF", dv01=-75.0, tenor=7.5)
        parallel = {"P": {**self.STEEPENER, "rates_bps": 40, "_curve_shocks": None}}
        flat_curve = {"P": {**self.STEEPENER, "rates_bps": 0,
                            "_curve_shocks": {"2Y": 40.0, "10Y": 40.0, "30Y": 40.0}}}
        a = engine.stress_test_v2([pos], 100_000, parallel)["P"]
        b = engine.stress_test_v2([pos], 100_000, flat_curve)["P"]
        assert a["pnl_usd"] == b["pnl_usd"]

    def test_key_rate_dv01_takes_precedence(self, engine):
        pos = self._treasury("BOND", dv01=-100.0, tenor=10.0, krd={2.0: -20.0, 30.0: -80.0})
        res = engine.stress_test_v2([pos], 100_000, {"S": self.STEEPENER})["S"]
        assert res["pnl_rate"] == pytest.approx(-20.0 * -50.0 + -80.0 * 50.0, abs=1)

    def test_position_without_location_uses_parallel_fallback(self, engine):
        pos = self._treasury("X", dv01=-100.0)
        scenario = {**self.STEEPENER, "rates_bps": 10}
        res = engine.stress_test_v2([pos], 100_000, {"S": scenario})["S"]
        assert res["pnl_rate"] == pytest.approx(-1000.0, abs=1)

    def test_pca_slope_scenario_separates_curve_ends(self, engine):
        """End to end: a PCA slope shock must move the 2Y and 30Y ends apart."""
        rng = np.random.default_rng(7)
        n = 500
        level = rng.normal(0, 0.0005, n)
        slope = rng.normal(0, 0.0003, n)
        tenors = {"2Y": -1.0, "5Y": -0.4, "10Y": 0.3, "30Y": 1.0}
        data = pd.DataFrame({
            t: 0.04 + np.cumsum(level + w * slope) for t, w in tenors.items()
        })
        pca = RiskEngine.pca_curve_scenarios(data)
        slope_up = pca["Slope (PC2) +2σ"]
        curve = slope_up["_curve_shocks"]
        assert np.sign(curve["2Y"]) != np.sign(curve["30Y"])
        long_bond = self._treasury("TLT", dv01=-170.0, tenor=17.0)
        short_bond = self._treasury("SHY", dv01=-19.0, tenor=1.9)
        r_long = engine.stress_test_v2([long_bond], 100_000, {"S": slope_up})["S"]["pnl_rate"]
        r_short = engine.stress_test_v2([short_bond], 100_000, {"S": slope_up})["S"]["pnl_rate"]
        assert np.sign(r_long) != np.sign(r_short)
