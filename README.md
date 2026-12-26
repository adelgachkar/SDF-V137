# SDF-V137 Project

Lattice simulation framework, provenance tracking, and quantum vacuum tensor calculations.

## Environment

- Python: 3.12.6
- Venv: .venv_312

## Gates

Every claim in `docs/` is only citable when these four commands are green:

```
python -m pytest -q -p no:zarr              # 1570 tests collected
python scripts/blacklist_check.py           # 14 rules, code + Markdown
python scripts/doc_manifest.py              # 26 documented files (incl. Negative_Results), shrink guard
python scripts/parameter_inventory.py --strict
```

## Reproducing from scratch (R8)

A fresh clone plus a hash-locked environment is reproduced by one command:

```
bash scripts/reproduce.sh            # full: fresh clone, locked venv, gates, all tests
bash scripts/reproduce.sh --quick    # fast smoke: focused R8 test subset
```

The lock file is `requirements.lock.txt` (17 pinned packages, 478 SHA-256 hashes,
CPython 3.12); install it directly with
`python -m pip install --require-hashes -r requirements.lock.txt`. The script
writes `results/reproduction_r8.json` and exits non-zero if any gate, artifact
comparison, or test fails. The full run on 2026-12-26 (fresh clone at commit
`5c8fcc5`, locked venv) passed all five gates, reproduced all deterministic
artifacts, and passed **1564 tests** in 1514.2 s (`R8 PASS`, mode `full`). The
earlier quick-mode run passed 70 tests; the gravity audit then added 6 tests
(1570 collected), verified separately. See `results/reproduction_r8.json`.

## Gravity placeholder audit

`python scripts/gravity_placeholder_audit.py --write` records
`results/gravity_placeholder_audit.json` with verdict `PLACEHOLDER_ONLY`: an
approximate gravity placeholder is only possible as an explicitly supplied
external background field, not as an internal or emergent mechanism (NR-5).

## Predictions

`docs/predictions/` holds pre-registered numbers: the mechanism and the pass
criterion are written and hashed *before* the arithmetic runs.

```
python scripts/verify_alpha_second_order.py --write   # PRED-001, verdict FAIL
```

PRED-001 fixed six second-order mechanisms from quantities the project already
defines and none reproduced the 0.0069259 gap in `alpha^-1`; see
[`docs/predictions/PRED-001-results.md`](docs/predictions/PRED-001-results.md).

Markdown errata may opt out of a single rule on a single line:
`<!-- blacklist: allow BL-04 -->`. After a *deliberate* edit of any document,
refresh the baseline with `python scripts/doc_manifest.py --update`; a document
that lost content is refused unless `--accept-shrink` is passed explicitly.
