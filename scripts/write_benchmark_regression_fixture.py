#!/usr/bin/env python
"""Write the ICg-Bench regression fixture for the current BENCHMARK_VERSION.

Run only when deliberately releasing a new benchmark version (after bumping
``icg_cast.benchmark.identity.BENCHMARK_VERSION`` and pinning its coefficient
digest). The fixture records summary statistics of a small cohort per variant;
``tests/test_benchmark_identity.py`` regenerates them and fails on any change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from icg_cast.benchmark.dgp import list_variants  # noqa: E402
from icg_cast.benchmark.identity import (  # noqa: E402
    BENCHMARK_VERSION,
    PINNED_COEFFICIENT_DIGESTS,
    benchmark_identity,
    regression_summary,
)

REGRESSION_CONFIG = {"n": 80, "months": 12, "seed": 7}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing fixture")
    args = parser.parse_args()
    out = REPO / "tests" / "fixtures" / f"benchmark_regression_{BENCHMARK_VERSION}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; a released benchmark fixture is immutable (use --force deliberately)")
    identities = {v: benchmark_identity(v) for v in list_variants()}
    if not all(i.matches_pinned_coefficients for i in identities.values()):
        raise SystemExit(
            f"registry digest does not match PINNED_COEFFICIENT_DIGESTS[{BENCHMARK_VERSION!r}]"
            f" ({PINNED_COEFFICIENT_DIGESTS.get(BENCHMARK_VERSION)})"
        )
    payload = {
        "benchmark_version": BENCHMARK_VERSION,
        "config": REGRESSION_CONFIG,
        "variants": {
            v: {"identity": identities[v].to_dict(), "summary": regression_summary(v, **REGRESSION_CONFIG)}
            for v in list_variants()
        },
    }
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
