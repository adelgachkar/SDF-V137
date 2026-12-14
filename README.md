# SDF-V137 Project

Lattice simulation framework, provenance tracking, and quantum vacuum tensor calculations.

## Environment

- Python: 3.12.6
- Venv: .venv_312

## Gates

Every claim in `docs/` is only citable when these four commands are green:

```
python -m pytest -q -p no:zarr              # 83 tests
python scripts/blacklist_check.py           # 14 rules, code + Markdown
python scripts/doc_manifest.py              # 21 documents, shrink guard
python scripts/parameter_inventory.py --strict
```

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
