"""Benchmark identity, pinned coefficient snapshot, and regression fixtures (plan A3)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from icg_cast import cli
from icg_cast.benchmark import dgp, generators
from icg_cast.benchmark.dgp import list_variants, load_variant
from icg_cast.benchmark.identity import (
    BENCHMARK_VERSION,
    PINNED_COEFFICIENT_DIGESTS,
    benchmark_identity,
    benchmark_registry,
    coefficient_digest,
    frozen_registry,
    frozen_registry_path,
    regression_summary,
    source_identity,
)
from icg_cast.coefficients.registry import active_registry, registry, save_registry, use_registry

FIXTURE = Path(__file__).resolve().parent / "fixtures" / f"benchmark_regression_{BENCHMARK_VERSION}.json"


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_frozen_registry_matches_pinned_snapshot_for_current_version() -> None:
    """The benchmark pin belongs to its snapshot, independently of live biology."""
    assert BENCHMARK_VERSION in PINNED_COEFFICIENT_DIGESTS
    assert coefficient_digest(frozen_registry()) == PINNED_COEFFICIENT_DIGESTS[BENCHMARK_VERSION]
    assert benchmark_registry() is frozen_registry()


def test_snapshot_tampering_is_rejected(tmp_path, monkeypatch) -> None:
    from icg_cast.benchmark import identity

    path = tmp_path / "snapshot.yaml"
    path.write_bytes(frozen_registry_path().read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(identity, "frozen_registry_path", lambda version: path)
    with pytest.raises(ValueError, match="snapshot checksum mismatch"):
        frozen_registry.__wrapped__()


def test_snapshot_values_must_match_the_scientific_pin(monkeypatch) -> None:
    monkeypatch.setitem(PINNED_COEFFICIENT_DIGESTS, BENCHMARK_VERSION, "0" * 64)
    with pytest.raises(ValueError, match="values differ from the pinned digest"):
        frozen_registry.__wrapped__()


def test_unknown_snapshot_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="no frozen coefficient snapshot"):
        frozen_registry("unknown")


def test_fresh_process_benchmark_ignores_live_registry_override(tmp_path, fixture) -> None:
    """Even import-time archetype tables from a different live registry cannot leak in."""
    changed = frozen_registry().replace_card("dynamics.latent_risk.intercept", default_value=-2.0)
    changed = changed.replace_card("archetypes.pah_tobacco_like.kcc", default_value=[0.0] * 10)
    changed = changed.replace_card("archetypes.pah_tobacco_like.signature", default_value="aging")
    override = save_registry(changed, tmp_path / "live.yaml")
    code = """
import json
from icg_cast.benchmark import generators
from icg_cast.benchmark.identity import benchmark_identity, coefficient_digest, regression_summary
from icg_cast.benchmark.dgp import list_variants
from icg_cast.coefficients import registry
from icg_cast.simulator import _dyn
from icg_cast.signatures import make_signature_profiles
live = coefficient_digest()
_dyn()  # prime caches under the live registry before entering the benchmark
make_signature_profiles()
out = {}
for name in list_variants():
    out[name] = regression_summary(name, n=80, months=12, seed=7)
    # Exported per-cohort entry points must also select the frozen snapshot.
    direct, _ = getattr(generators, 'generate_' + name)(n=80, months=12, seed=7)
    assert direct['future_event_probability'].mean() == out[name]['mean_event_probability']
    assert benchmark_identity(name).matches_pinned_coefficients
    assert coefficient_digest() == live
assert registry().get('dynamics.latent_risk.intercept') == -2.0
assert _dyn().risk_intercept == -2.0
print(json.dumps(out))
"""
    env = {**os.environ, "ICG_CAST_COEFFICIENTS_PATH": str(override),
           "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path,
                          capture_output=True, text=True, check=True)
    summaries = json.loads(proc.stdout)
    for name, summary in summaries.items():
        assert summary == pytest.approx(fixture["variants"][name]["summary"], rel=1e-7, abs=1e-10, nan_ok=True)


def test_fixture_identities_match_current_identities(fixture: dict) -> None:
    assert fixture["benchmark_version"] == BENCHMARK_VERSION
    assert set(fixture["variants"]) == set(list_variants())
    for name, entry in fixture["variants"].items():
        current = benchmark_identity(name).to_dict()
        assert current == entry["identity"], name


@pytest.mark.parametrize("variant", list_variants())
def test_generator_behaviour_matches_regression_fixture(fixture: dict, variant: str) -> None:
    """A generator or outcome change without a benchmark version bump fails here."""
    expected = fixture["variants"][variant]["summary"]
    observed = regression_summary(variant, **fixture["config"])
    assert set(observed) == set(expected)
    mismatched = {
        key: (expected[key], observed[key])
        for key in expected
        if not (
            (math.isnan(expected[key]) and math.isnan(observed[key]))
            or math.isclose(expected[key], observed[key], rel_tol=1e-7, abs_tol=1e-10)
        )
    }
    assert not mismatched, f"{variant}: {len(mismatched)} summaries changed, e.g. {list(mismatched.items())[:3]}"


def test_coefficient_value_change_alters_identity_but_not_variant_hash() -> None:
    base = registry()
    name = "dynamics.latent_risk.epigenetic_coupling"
    edited = base.replace_card(name, default_value=base.get(name) * 1.01)

    before = benchmark_identity("linear_lowhet", base)
    after = benchmark_identity("linear_lowhet", edited)
    assert after.coefficient_digest != before.coefficient_digest
    assert after.identity_hash != before.identity_hash
    assert not after.matches_pinned_coefficients
    # The limitation this module exists to cover:
    assert after.variant_config_hash == before.variant_config_hash == load_variant("linear_lowhet").hash()

    with use_registry(edited):
        assert benchmark_identity("linear_lowhet").coefficient_digest == after.coefficient_digest


def test_provenance_text_does_not_alter_identity() -> None:
    base = registry()
    name = "dynamics.latent_risk.epigenetic_coupling"
    reworded = base.replace_card(name, notes="reworded note", source="new citation")
    assert coefficient_digest(reworded) == coefficient_digest(base)


def test_effect_direction_change_alters_digest() -> None:
    base = registry()
    name = "dynamics.latent_risk.epigenetic_coupling"
    flipped = base.replace_card(name, effect_direction=-(base.card(name).effect_direction or 1))
    assert coefficient_digest(flipped) != coefficient_digest(base)


def test_equal_int_and_float_values_hash_alike() -> None:
    base = registry()
    name = next(c.name for c in base if isinstance(c.default_value, float) and c.default_value.is_integer())
    as_int = base.replace_card(name, default_value=int(base.card(name).default_value))
    assert coefficient_digest(as_int) == coefficient_digest(base)


def test_variant_config_change_alters_identity() -> None:
    v = load_variant("linear_lowhet")
    assert benchmark_identity(replace(v, n=401)).identity_hash != benchmark_identity(v).identity_hash


def test_source_identity_records_registry_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ICG_CAST_COEFFICIENTS_PATH", str(tmp_path / "missing.yaml"))
    src = source_identity()
    assert Path(src["registry_path"]) == frozen_registry_path()
    assert len(src["registry_file_sha256"]) == 64
    assert src["package_version"]


def test_bench_info_uses_the_same_signs_as_the_reported_identity(monkeypatch, capsys):
    observed = []
    directions = cli.dgp_directions

    def record_registry(name):
        observed.append(active_registry())
        return directions(name)

    monkeypatch.setattr(cli, "dgp_directions", record_registry)
    selected = frozen_registry().replace_card("dynamics.latent_risk.dna_coupling", effect_direction=-1)
    assert cli.main(["bench", "info", "linear_lowhet"]) == 0
    with use_registry(selected):
        assert cli.main(["bench", "info", "linear_lowhet"]) == 0
    assert observed == [frozen_registry(), selected]
    assert active_registry() is None
    output = capsys.readouterr().out
    assert coefficient_digest(selected) in output


def test_registered_metadata_is_isolated_from_callers(monkeypatch, capsys) -> None:
    monkeypatch.setattr(dgp, "_REGISTRY", dgp._REGISTRY.copy())
    assert list_variants() == generators.list_generator_names()
    original = load_variant("linear_lowhet")
    key = original.hash()
    original.extra["noise"] = 0.1
    assert load_variant(original.name).hash() == key
    custom = replace(original, name="metadata_only")
    dgp.register_variant(custom)
    custom.extra.clear()
    assert load_variant(custom.name).extra == {"noise": 0.1}
    assert cli.main(["bench", "list"]) == 0
    assert key in capsys.readouterr().out
    assert cli.main(["bench", "info", custom.name]) == 0
    assert load_variant(custom.name).hash() in capsys.readouterr().out
    for command in ("run", "audit"):
        with pytest.raises(SystemExit) as exc:
            cli.main(["bench", command, "--cohort", custom.name, "--variant", "sign_constrained"])
        assert exc.value.code == 2
        assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("kwargs", [
    {"seed": -1}, {"mask_seed": -1}, {"masking_rate": True},
    {"masking_rate": "0.5"}, {"masking_rate": float("nan")},
])
def test_invalid_mask_options_fail_before_generation(kwargs, monkeypatch):
    def unexpected(**_):
        pytest.fail("Invalid arguments should be checked before generation")

    monkeypatch.setattr(generators, "generate_nonlinear_mixhost", unexpected)
    with pytest.raises(ValueError):
        generators.generate_partial_observability(**kwargs)


def test_regression_fixture_is_sensitive_to_a_coefficient_change(fixture: dict) -> None:
    """Guard against a fixture that cannot fail."""
    base = registry()
    name = "dynamics.latent_risk.epigenetic_coupling"
    with use_registry(base.replace_card(name, default_value=base.get(name) * 1.5)):
        assert benchmark_registry() is registry()
        assert not benchmark_identity("linear_lowhet").matches_pinned_coefficients
        observed = regression_summary("linear_lowhet", **fixture["config"])
    expected = fixture["variants"]["linear_lowhet"]["summary"]
    assert not math.isclose(observed["mean_event_probability"], expected["mean_event_probability"], rel_tol=1e-7)
    assert active_registry() is None
    restored = regression_summary("linear_lowhet", **fixture["config"])
    assert restored == pytest.approx(expected, rel=1e-7, abs=1e-10, nan_ok=True)
