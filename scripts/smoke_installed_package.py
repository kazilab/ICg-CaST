#!/usr/bin/env python
"""Installed-package smoke check (completion plan A2).

Builds the wheel and source distribution, installs each into a fresh virtual
environment, and runs the supported CLI workflows with tiny inputs from an
unrelated temporary directory. ``ICG_CAST_COEFFICIENTS_PATH`` and
``PYTHONPATH`` are removed from the environment, so the package must find its
bundled data without a source-path override.

Usage (from a source checkout)::

    python scripts/smoke_installed_package.py               # build, then check both
    python scripts/smoke_installed_package.py --dist-dir dist --only wheel

Dependencies are installed from the configured package index; pass
``--pip-arg=--find-links=<wheelhouse> --pip-arg=--no-index`` to run offline.
Exit status is 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Check:
    name: str
    argv: tuple[str, ...]
    expect_exit: int = 0
    expect_output: str | None = None


def _checks() -> list[Check]:
    tiny = ("--n", "200", "--months", "36", "--seed", "3")
    return [
        Check(
            "package data resolves inside the install",
            ("python", "-c",
             "import icg_cast, sys; from pathlib import Path;"
             "from icg_cast.coefficients import default_registry_path, registry;"
             "from icg_cast.audit.validate_reviews import bundled_review_path;"
             "pkg = Path(icg_cast.__file__).resolve().parent;"
             "paths = [default_registry_path().resolve(), bundled_review_path().resolve()];"
             "assert all(p.is_file() and pkg in p.parents for p in paths), paths;"
             "assert sys.prefix != sys.base_prefix;"
             "print(len(registry().names()), 'cards from', paths[0])"),
            expect_output="cards from",
        ),
        Check(
            "frozen benchmark snapshot resolves inside the install",
            ("python", "-c",
             "import icg_cast; from pathlib import Path;"
             "from icg_cast.benchmark.identity import frozen_registry, frozen_registry_path, benchmark_identity;"
             "pkg = Path(icg_cast.__file__).resolve().parent;"
             "assert pkg in frozen_registry_path().resolve().parents;"
             "assert len(frozen_registry()) > 100;"
             "assert benchmark_identity('linear_lowhet').matches_pinned_coefficients;"
             "print('frozen benchmark snapshot verified')"),
            expect_output="frozen benchmark snapshot verified",
        ),
        Check("simulate", ("icg-cast", "simulate", *tiny, "--outdir", "sim", "--no-plots")),
        Check("train", ("icg-cast", "train", "--cohort", "sim/synthetic_icg_cohort.csv",
                        "--outdir", "train", "--no-plots")),
        Check("evaluate", ("icg-cast", "evaluate", "--cohort", "sim/synthetic_icg_cohort.csv",
                           "--model", "train/model_bundle.joblib", "--outdir", "eval")),
        Check("graph", ("icg-cast", "graph", "--outdir", "graph")),
        Check("make-demo", ("icg-cast", "make-demo", *tiny, "--outdir", "demo", "--no-plots")),
        Check("calibrate (no inputs)", ("icg-cast", "calibrate", "--outdir", "calib")),
        Check("coeffs list", ("icg-cast", "coeffs", "list", "--prefix", "dynamics.latent_risk")),
        Check("coeffs audit", ("icg-cast", "coeffs", "audit")),
        Check("coeffs sensitivity", ("icg-cast", "coeffs", "sensitivity", "--n", "30", "--months", "6",
                                     "--coefficients", "dynamics.latent_risk.clone_coupling",
                                     "--outdir", "audit")),
        Check(
            "review gate on the bundled record (pending decisions must not pass)",
            ("python", "-m", "icg_cast.audit.validate_reviews",
             "--require", "dynamics.latent_risk.clone_coupling"),
            expect_exit=1,
            expect_output="[not_approved]",
        ),
        Check("bench list", ("icg-cast", "bench", "list")),
        Check("bench info", ("icg-cast", "bench", "info", "misspecified_signs")),
        Check("bench run", ("icg-cast", "bench", "run", "--cohort", "linear_lowhet", "--variant", "v0_1",
                            "--n", "300", "--months", "24", "--seed", "7")),
        Check("bench audit", ("icg-cast", "bench", "audit", "--cohort", "linear_lowhet",
                              "--variant", "sign_constrained", "--n", "300", "--months", "24",
                              "--seed", "7", "--out", "bench_audit.csv")),
        Check("bench sweep is source-checkout only", ("icg-cast", "bench", "sweep"),
              expect_exit=2, expect_output="source-checkout command"),
        Check("bench plots is source-checkout only", ("icg-cast", "bench", "plots"),
              expect_exit=2, expect_output="source-checkout command"),
    ]


def _run(argv: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, check=False)


def _build(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(outdir), str(REPO)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit("build failed")
    shutil.rmtree(REPO / "build", ignore_errors=True)


def _clean_env(bindir: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in {"ICG_CAST_COEFFICIENTS_PATH", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}}
    env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
    env["MPLBACKEND"] = "Agg"
    return env


def _check_distribution(dist: Path, *, python: str, pip_args: list[str], keep: bool) -> bool:
    label = "sdist" if dist.name.endswith(".tar.gz") else "wheel"
    root = Path(tempfile.mkdtemp(prefix=f"icg-cast-smoke-{label}-"))
    env_dir, work = root / "venv", root / "work"
    work.mkdir()
    print(f"\n== {label}: {dist.name}\n   environment: {env_dir}\n   working dir: {work}")
    subprocess.run([python, "-m", "venv", str(env_dir)], check=True)
    bindir = env_dir / ("Scripts" if os.name == "nt" else "bin")
    env = _clean_env(bindir)
    install = _run([str(bindir / "python"), "-m", "pip", "install", "-q", *pip_args, str(dist)],
                   cwd=work, env=env)
    if install.returncode != 0:
        print(f"   FAIL install\n{install.stdout}{install.stderr}")
        return False

    ok = True
    for check in _checks():
        argv = list(check.argv)
        argv[0] = str(bindir / argv[0])
        t0 = time.perf_counter()
        proc = _run(argv, cwd=work, env=env)
        elapsed = time.perf_counter() - t0
        output = proc.stdout + proc.stderr
        passed = proc.returncode == check.expect_exit and (
            check.expect_output is None or check.expect_output in output
        )
        ok &= passed
        print(f"   {'PASS' if passed else 'FAIL'} {check.name} (exit {proc.returncode}, {elapsed:.1f}s)")
        if not passed:
            print("      expected exit", check.expect_exit,
                  f"and output containing {check.expect_output!r}" if check.expect_output else "")
            print("      " + output.strip().replace("\n", "\n      ")[-2000:])
    if keep:
        print(f"   kept {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist-dir", type=Path, default=None,
                        help="use existing distributions instead of building into a temporary directory")
    parser.add_argument("--only", choices=("wheel", "sdist"), default=None)
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter used to create the test environments")
    parser.add_argument("--pip-arg", action="append", default=[], dest="pip_args")
    parser.add_argument("--keep", action="store_true", help="keep the environments and outputs")
    args = parser.parse_args(argv)

    if args.dist_dir is None:
        dist_dir = Path(tempfile.mkdtemp(prefix="icg-cast-dist-"))
        _build(dist_dir)
    else:
        dist_dir = args.dist_dir
    wheels = sorted(dist_dir.glob("icg_cast-*.whl"))
    sdists = sorted(dist_dir.glob("icg_cast-*.tar.gz"))
    targets = {"wheel": wheels[-1:], "sdist": sdists[-1:]}
    selected = [d for kind, ds in targets.items() if args.only in (None, kind) for d in ds]
    if not selected:
        raise SystemExit(f"no distributions found in {dist_dir}")

    results = {d.name: _check_distribution(d, python=args.python, pip_args=args.pip_args, keep=args.keep)
               for d in selected}
    print()
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
