"""Visualizer script for multi-cycle phase residual drift and step dynamics."""

import sys
from pathlib import Path

# Ensure project root is available in module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_valve_node import PhenomenologicalParameters


def run_visual_audit(num_cycles: int = 100) -> None:
    params = PhenomenologicalParameters(
        kappa_transfer=0.0,
        force_threshold=0.0,
        force_scale=1.0,
        inlet_gain=0.2,
        outlet_gain=0.2,
        inlet_baseline=0.5,
        outlet_baseline=0.5,
        beta_flexo=0.0,
    )
    sim = SDFV137CycleSimulator(parameters=params, closure_ratio=0.1)
    report = sim.audit_multi_cycle_drift(num_cycles=num_cycles)
    delta_0 = sim.nco.params.delta_0

    print("=" * 60)
    print(f"SDF-V137 MULTI-CYCLE DRIFT AUDIT ({num_cycles} CYCLES)")
    print("=" * 60)
    print(f"Angular Gap (delta_0) : {delta_0:.9f} rad")
    print(f"146-step cycles       : {report.steps_146_count} ({(1-report.fraction_147)*100:.1f}%)")
    print(f"147-step cycles       : {report.steps_147_count} ({report.fraction_147*100:.1f}%)")
    print(f"Min Residual Phase    : {report.min_residual:.9f} rad")
    print(f"Max Residual Phase    : {report.max_residual:.9f} rad")
    print(f"Mean Residual Phase   : {report.mean_residual:.9f} rad")
    print(f"Std Dev Residual Phase: {report.std_residual:.9f} rad")
    print(f"Step Jitter Observed  : {report.has_step_count_jitter}")
    print("=" * 60)

    try:
        import matplotlib.pyplot as plt
        cycles = list(range(1, num_cycles + 1))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Plot 1: Residual Drift
        ax1.plot(cycles, report.residuals, marker='o', markersize=3, color='steelblue', label='Residual Phase (rad)')
        ax1.axhline(delta_0, color='crimson', linestyle='--', label=r'$\delta_0$ Upper Bound')
        ax1.axhline(report.mean_residual, color='darkorange', linestyle=':', label=f'Mean = {report.mean_residual:.4f} rad')
        ax1.set_ylabel('Residual Phase (rad)')
        ax1.set_title(f'SDF-V137 NCO Phase Residual Drift across {num_cycles} Consecutive Cycles')
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(loc='upper right')

        # Plot 2: Steps per Cycle
        colors = ['tab:red' if s == 146 else 'tab:green' for s in report.cycle_steps]
        ax2.scatter(cycles, report.cycle_steps, c=colors, s=25, zorder=3)
        ax2.plot(cycles, report.cycle_steps, color='gray', linestyle='--', alpha=0.4, zorder=2)
        ax2.set_yticks([146, 147])
        ax2.set_ylabel('Steps to Trigger')
        ax2.set_xlabel('Cycle Index')
        ax2.set_title('Step Count Jitter (146 vs 147 Steps)')
        ax2.grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()
        output_path = "multi_cycle_drift_analysis.png"
        plt.savefig(output_path, dpi=300)
        print(f"Plot successfully saved to: {output_path}")
    except ImportError:
        print("[Note] matplotlib is not installed. Audit table printed above.")


if __name__ == "__main__":
    run_visual_audit(100)
