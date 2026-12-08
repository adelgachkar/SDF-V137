"""Unit tests for SDF-V137 Spectral Analysis Module."""

import math
import unittest
import numpy as np

from src.sdf_v137_spectral_analysis import SDFV137SpectralAnalyzer, SpectralDiagnostics


class TestSDFV137SpectralAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = SDFV137SpectralAnalyzer()

    def test_cumulative_phase_strictly_monotonic(self) -> None:
        data = self.analyzer.simulate_continuous_trajectory(num_cycles=10)
        cum_phase = data["cumulative_phase"]
        self.assertTrue(len(cum_phase) > 0)
        # Check that consecutive phase differences are strictly positive and close to delta_0
        diffs = np.diff(cum_phase)
        self.assertTrue(np.all(diffs > 0))
        expected_delta = self.analyzer.params.delta_0
        np.testing.assert_allclose(diffs, expected_delta, rtol=1e-5)

    def test_cycle_length_distribution_matches_p147(self) -> None:
        num_cycles = 200
        diagnostics, data = self.analyzer.analyze(num_cycles=num_cycles)
        
        # Verify cycles only consist of 146 or 147 steps
        unique_lengths = set(diagnostics.cycle_lengths)
        self.assertTrue(unique_lengths.issubset({146, 147}))
        
        # Verify fraction of 147 steps is close to theoretical ~0.816864
        self.assertAlmostEqual(diagnostics.fraction_147, diagnostics.theoretical_147_fraction, delta=0.08)

    def test_psd_fallback_and_peak_frequency(self) -> None:
        # Create a synthetic sinusoidal test signal
        fs = 100.0
        t = np.arange(1000) / fs
        f0 = 10.0
        signal = np.sin(2 * np.pi * f0 * t)

        freqs, psd = SDFV137SpectralAnalyzer.compute_psd(signal, fs=fs, nperseg=256)
        peak_f = freqs[np.argmax(psd)]
        self.assertAlmostEqual(peak_f, f0, delta=1.0)

    def test_numerical_diagnostics_unitless_properties(self) -> None:
        diagnostics, _ = self.analyzer.analyze(num_cycles=30)
        self.assertEqual(diagnostics.total_cycles, 30)
        self.assertGreater(diagnostics.cumulative_phase_end, 30 * 6 * math.pi)
        self.assertGreater(diagnostics.mean_jitter, 0.0)
        self.assertLess(diagnostics.mean_jitter, self.analyzer.params.delta_0)
        self.assertTrue(len(diagnostics.harmonics) > 0)


if __name__ == "__main__":
    unittest.main()
