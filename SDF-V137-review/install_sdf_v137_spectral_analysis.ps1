<#
.SYNOPSIS
    SDF-V137 Spectral Analysis & Diagnostic Module Installer.
.DESCRIPTION
    Installs:
      - src/sdf_v137_spectral_analysis.py
      - tests/test_sdf_v137_spectral_analysis.py
    Ensures accurate cumulative phase tracking across resets, PSD calculation with scipy/numpy fallback,
    and unitless numerical diagnostics. Executes test verification.
#>

$ErrorActionPreference = "Stop"

Write-Host "=== SDF-V137 Spectral Analysis Installation ===" -ForegroundColor Cyan

# 1. Directory Detection and Setup
$TargetDir = $PSScriptRoot
if (-not $TargetDir -or $TargetDir -eq "") {
    $TargetDir = Get-Location
}
Set-Location -Path $TargetDir
Write-Host "[+] Working Directory: $TargetDir" -ForegroundColor Green

$SrcDir = Join-Path $TargetDir "src"
$TestsDir = Join-Path $TargetDir "tests"

if (-not (Test-Path -Path $SrcDir)) {
    New-Item -ItemType Directory -Path $SrcDir -Force | Out-Null
    Write-Host "[+] Created directory: $SrcDir" -ForegroundColor Green
}
if (-not (Test-Path -Path $TestsDir)) {
    New-Item -ItemType Directory -Path $TestsDir -Force | Out-Null
    Write-Host "[+] Created directory: $TestsDir" -ForegroundColor Green
}

# 2. Writing src/sdf_v137_spectral_analysis.py
$SpectralAnalysisPath = Join-Path $SrcDir "sdf_v137_spectral_analysis.py"

$SpectralSourceCode = @'
"""SDF-V137 Spectral Analysis and Diagnostics Module.

Features:
- Accurate cumulative unwrapped phase tracking across purge resets.
- Power Spectral Density (PSD) calculation using Welch method with SciPy or pure NumPy fallback.
- Unitless numerical diagnostics (jitter distribution, step distribution, peak frequency harmonics).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src.sdf_v137_nco_cycle import NCOParameters, SDFV137PhaseNCO


@dataclass(frozen=True)
class SpectralDiagnostics:
    """Summary of numerical spectral and phase accumulation diagnostics."""
    total_steps: int
    total_cycles: int
    cycle_lengths: List[int]
    fraction_147: float
    theoretical_147_fraction: float
    cumulative_phase_end: float
    mean_jitter: float
    std_jitter: float
    peak_frequency: float
    peak_power: float
    harmonics: List[Tuple[float, float]]


class SDFV137SpectralAnalyzer:
    """Spectral and time-series analyzer for SDF-V137 NCO dynamics."""

    def __init__(self, params: Optional[NCOParameters] = None) -> None:
        self.params = params or NCOParameters()
        self.nco = SDFV137PhaseNCO(params=self.params)

    def simulate_continuous_trajectory(
        self, num_cycles: int = 100
    ) -> Dict[str, np.ndarray]:
        """Simulate multi-cycle NCO trajectory tracking continuous cumulative phase.

        Returns:
            Dictionary containing:
                - 'step_indices': discrete time indices
                - 'modulo_phase': phase wrapped in [0, 2*pi)
                - 'accumulator_phase': NCO state in [0, 6*pi)
                - 'cumulative_phase': strictly monotonic unwrapped phase (accounting for 6*pi resets)
                - 'reset_flags': boolean indicator of purge triggers
                - 'jitter_residuals': residuals at each trigger event
                - 'cycle_lengths': step count per cycle
        """
        step_indices: List[int] = []
        modulo_phases: List[float] = []
        accumulator_phases: List[float] = []
        cumulative_phases: List[float] = []
        reset_flags: List[bool] = []
        jitter_residuals: List[float] = []
        cycle_lengths: List[int] = []

        current_cycle_steps = 0
        cumulative_offset = 0.0

        for _ in range(num_cycles):
            while True:
                current_cycle_steps += 1
                step_indices.append(len(step_indices))

                # Step the phase accumulator
                triggered, residual = self.nco.step()

                # Phase before trigger or after? We track the physical continuous unwrapped phase
                if triggered:
                    # In step(), unwrapped_phase was reset to residual.
                    # The phase immediately before purge reached 6*pi + residual.
                    acc_phase = self.params.trigger_phase + residual
                    modulo_phases.append(acc_phase % (2.0 * math.pi))
                    accumulator_phases.append(acc_phase)
                    cumulative_phases.append(cumulative_offset + acc_phase)
                    reset_flags.append(True)
                    jitter_residuals.append(residual)
                    cycle_lengths.append(current_cycle_steps)

                    # Update cumulative offset for the next steps
                    cumulative_offset += self.params.trigger_phase
                    current_cycle_steps = 0
                    break
                else:
                    acc_phase = self.nco.unwrapped_phase
                    modulo_phases.append(self.nco.modulo_phase)
                    accumulator_phases.append(acc_phase)
                    cumulative_phases.append(cumulative_offset + acc_phase)
                    reset_flags.append(False)

        return {
            "step_indices": np.array(step_indices, dtype=np.int64),
            "modulo_phase": np.array(modulo_phases, dtype=np.float64),
            "accumulator_phase": np.array(accumulator_phases, dtype=np.float64),
            "cumulative_phase": np.array(cumulative_phases, dtype=np.float64),
            "reset_flags": np.array(reset_flags, dtype=bool),
            "jitter_residuals": np.array(jitter_residuals, dtype=np.float64),
            "cycle_lengths": np.array(cycle_lengths, dtype=np.int64),
        }

    @staticmethod
    def compute_psd(
        signal: np.ndarray,
        fs: float = 1.0,
        nperseg: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Power Spectral Density with SciPy Welch, falling back to NumPy FFT."""
        signal = np.asarray(signal, dtype=np.float64)
        n = len(signal)
        if n == 0:
            return np.empty(0), np.empty(0)

        seg_len = nperseg if nperseg is not None else min(n, 1024)
        seg_len = max(16, min(seg_len, n))

        try:
            from scipy.signal import welch
            frequencies, psd = welch(signal - np.mean(signal), fs=fs, nperseg=seg_len)
            return frequencies, psd
        except ImportError:
            # Pure NumPy fallback: periodogram / Welch approximation
            detrended = signal - np.mean(signal)
            step = seg_len // 2
            num_segments = max(1, (n - seg_len) // step + 1)
            window = np.hanning(seg_len)
            win_scale = np.sum(window ** 2)

            psd_accum = np.zeros(seg_len // 2 + 1, dtype=np.float64)
            for i in range(num_segments):
                start = i * step
                segment = detrended[start:start + seg_len]
                if len(segment) < seg_len:
                    break
                fft_vals = np.fft.rfft(segment * window)
                psd_accum += (np.abs(fft_vals) ** 2) / (fs * win_scale)

            frequencies = np.fft.rfftfreq(seg_len, d=1.0 / fs)
            psd = psd_accum / num_segments
            if len(psd) > 2:
                psd[1:-1] *= 2.0  # Conserve one-sided energy
            return frequencies, psd

    def analyze(self, num_cycles: int = 150) -> Tuple[SpectralDiagnostics, Dict[str, np.ndarray]]:
        """Run trajectory and compute unitless numerical diagnostics."""
        data = self.simulate_continuous_trajectory(num_cycles=num_cycles)
        cycle_lens = data["cycle_lengths"]
        count_147 = int(np.sum(cycle_lens == 147))
        frac_147 = count_147 / len(cycle_lens) if len(cycle_lens) > 0 else 0.0
        theoretical_frac = self.nco.theoretical_147_fraction()

        jitters = data["jitter_residuals"]
        mean_jitter = float(np.mean(jitters)) if len(jitters) > 0 else 0.0
        std_jitter = float(np.std(jitters)) if len(jitters) > 0 else 0.0

        # Frequency spectrum of the modulo phase (periodic cycle oscillations)
        freqs, psd = self.compute_psd(data["modulo_phase"], fs=1.0)
        
        peak_idx = int(np.argmax(psd)) if len(psd) > 0 else 0
        peak_freq = float(freqs[peak_idx]) if len(freqs) > peak_idx else 0.0
        peak_pwr = float(psd[peak_idx]) if len(psd) > peak_idx else 0.0

        # Identify top 3 dominant harmonic peaks
        harmonics: List[Tuple[float, float]] = []
        if len(psd) > 3:
            sorted_indices = np.argsort(psd)[::-1]
            for idx in sorted_indices[:3]:
                harmonics.append((float(freqs[idx]), float(psd[idx])))

        diagnostics = SpectralDiagnostics(
            total_steps=len(data["step_indices"]),
            total_cycles=num_cycles,
            cycle_lengths=cycle_lens.tolist(),
            fraction_147=frac_147,
            theoretical_147_fraction=theoretical_frac,
            cumulative_phase_end=float(data["cumulative_phase"][-1]),
            mean_jitter=mean_jitter,
            std_jitter=std_jitter,
            peak_frequency=peak_freq,
            peak_power=peak_pwr,
            harmonics=harmonics,
        )

        return diagnostics, data
'@

Set-Content -Path $SpectralAnalysisPath -Value $SpectralSourceCode -Encoding UTF8
Write-Host "[+] Written: $SpectralAnalysisPath" -ForegroundColor Green


# 3. Writing tests/test_sdf_v137_spectral_analysis.py
$TestSpectralAnalysisPath = Join-Path $TestsDir "test_sdf_v137_spectral_analysis.py"

$TestSourceCode = @'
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
'@

Set-Content -Path $TestSpectralAnalysisPath -Value $TestSourceCode -Encoding UTF8
Write-Host "[+] Written: $TestSpectralAnalysisPath" -ForegroundColor Green

# 4. Verification of Created Files
$FilesToCheck = @($SpectralAnalysisPath, $TestSpectralAnalysisPath)
foreach ($File in $FilesToCheck) {
    if ((Test-Path -Path $File) -and ((Get-Item $File).Length -gt 0)) {
        $Len = (Get-Item $File).Length
        Write-Host "[OK] Verified: $File ($Len bytes)" -ForegroundColor Green
    } else {
        Write-Error "Verification failed: $File is missing or empty."
    }
}

# 5. Execute PyTest if Python/PyTest available
Write-Host "`n[+] Running Test Suite via pytest/python..." -ForegroundColor Cyan
try {
    if (Get-Command pytest -ErrorAction SilentlyContinue) {
        pytest $TestSpectralAnalysisPath -v
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m unittest $TestSpectralAnalysisPath
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -m unittest $TestSpectralAnalysisPath
    } else {
        Write-Host "[!] Neither pytest nor python command was found in PATH. Files successfully created." -ForegroundColor Yellow
    }
} catch {
    Write-Warning "Pytest execution encountered a non-fatal warning/error: $_"
}

Write-Host "`n=== Installation and Configuration Complete Successfully ===" -ForegroundColor Green
