"""Unit tests for DSC signal-to-concentration conversion."""

from typing import Any

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import LevenbergMarquardtFitter, LMFitterConfig
from osipy.dsc.concentration import (
    delta_r2_to_concentration,
    gamma_variate_fit,
    signal_to_delta_r2,
)


class TestSignalToDeltaR2:
    """Tests for signal to ΔR2* conversion."""

    def test_basic_conversion(self) -> None:
        """Test basic signal to ΔR2* conversion."""
        te = 30.0  # ms
        n_timepoints = 60

        # Create synthetic signal with bolus passage
        baseline_signal = 1000.0
        signal = np.ones(n_timepoints) * baseline_signal

        # Simulate signal drop during bolus
        for i in range(15, 40):
            # Gaussian-like signal drop
            t_rel = (i - 25) / 5
            signal[i] = baseline_signal * np.exp(-np.exp(-(t_rel**2)) * 0.5)

        delta_r2 = signal_to_delta_r2(signal, te, baseline_frames=10)

        assert delta_r2.shape == signal.shape
        # Baseline should be ~0
        assert np.allclose(delta_r2[:10], 0, atol=0.1)
        # Peak should be positive (signal drop -> positive ΔR2*)
        assert np.max(delta_r2) > 0

    def test_4d_data(self) -> None:
        """Test conversion on 4D data."""
        te = 25.0
        shape = (4, 4, 2, 50)

        signal = np.random.rand(*shape) * 500 + 500
        # Add signal drop
        signal[..., 15:30] *= 0.7

        delta_r2 = signal_to_delta_r2(signal, te, baseline_frames=10)

        assert delta_r2.shape == shape
        assert np.all(np.isfinite(delta_r2))

    def test_custom_baseline_indices(self) -> None:
        """Test with custom baseline indices."""
        te = 30.0
        signal = np.random.rand(50) * 800 + 200

        baseline_idx = np.array([5, 6, 7, 8, 9])
        delta_r2 = signal_to_delta_r2(signal, te, baseline_indices=baseline_idx)

        assert delta_r2.shape == signal.shape

    def test_invalid_te_raises(self) -> None:
        """Test that invalid TE raises error."""
        signal = np.random.rand(30)

        with pytest.raises(DataValidationError):
            signal_to_delta_r2(signal, te=-5.0)


class TestDeltaR2ToConcentration:
    """Tests for ΔR2* to concentration conversion."""

    def test_basic_conversion(self) -> None:
        """Test basic ΔR2* to concentration."""
        delta_r2 = np.array([0, 5, 10, 8, 3, 1])  # s⁻¹
        r2_star = 32.0  # s⁻¹ mM⁻¹

        concentration = delta_r2_to_concentration(delta_r2, r2_star)

        expected = delta_r2 / r2_star
        assert np.allclose(concentration, expected)

    def test_field_strength_scaling(self) -> None:
        """Test relaxivity scaling with field strength."""
        delta_r2 = np.ones(10) * 10  # s⁻¹
        r2_star = 32.0

        conc_1_5T = delta_r2_to_concentration(delta_r2, r2_star, field_strength=1.5)
        conc_3T = delta_r2_to_concentration(delta_r2, r2_star, field_strength=3.0)

        # Higher field = higher relaxivity = lower apparent concentration
        assert np.all(conc_3T < conc_1_5T)

    def test_4d_data(self) -> None:
        """Test conversion on 4D data."""
        shape = (8, 8, 4, 40)
        delta_r2 = np.random.rand(*shape) * 15

        concentration = delta_r2_to_concentration(delta_r2)

        assert concentration.shape == shape
        assert np.all(concentration >= 0)


class TestGammaVariateFit:
    """Tests for gamma-variate fitting and fitter configuration."""

    @staticmethod
    def _synthetic_curve() -> tuple[np.ndarray, np.ndarray]:
        time = np.linspace(0.0, 60.0, 61)
        t0, alpha, beta, k = 10.0, 3.0, 4.0, 0.25
        dt = np.maximum(time - t0, 0.0)
        conc = np.where(time > t0, k * (dt**alpha) * np.exp(-dt / beta), 0.0)
        return conc, time

    def test_accepts_fitter_config_and_instance(self) -> None:
        """Configurable LM settings and fitter instances run cleanly."""
        conc, time = self._synthetic_curve()

        curve_default, params_default = gamma_variate_fit(conc, time)
        cfg = LMFitterConfig(max_iterations=25, tolerance=1e-4, r2_threshold=0.8)
        curve_cfg, params_cfg = gamma_variate_fit(conc, time, fitter=cfg)
        curve_inst, params_inst = gamma_variate_fit(
            conc, time, fitter=LevenbergMarquardtFitter(max_iterations=25)
        )

        assert curve_default.shape == conc.shape
        assert np.allclose(curve_cfg, conc, atol=0.5)
        assert np.allclose(curve_inst, conc, atol=0.5)
        assert params_default["peak_time"] == pytest.approx(22.0, abs=1.5)
        assert params_inst["peak_time"] == pytest.approx(params_cfg["peak_time"])
        assert params_cfg["mtt"] == pytest.approx(12.0, abs=2.0)

    def test_invalid_fitter_raises(self) -> None:
        """Unknown fitter name or invalid fitter type raises instead of fallback."""
        conc, time = self._synthetic_curve()

        with pytest.raises(DataValidationError):
            gamma_variate_fit(conc, time, fitter="nonexistent")

        invalid_fitter: Any = 123
        with pytest.raises(TypeError):
            gamma_variate_fit(conc, time, fitter=invalid_fitter)
