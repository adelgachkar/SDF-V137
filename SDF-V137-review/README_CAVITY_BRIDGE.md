# Install/copy these changes

From the repository root, copy the archive contents preserving directories. They add two modules under `src/`, one CLI, one documentation page, and the focused tests. Install the project in its supported Python environment (`python -m pip install -e ".[dev]"`), then run `pytest -q tests/test_sdf_v137_cavity_nco_bridge.py`. Run the CLI as documented in `docs/SDF_V137_Cavity_NCO_Bridge.md`. This archive is a patch bundle; it does not apply changes to another local checkout.
