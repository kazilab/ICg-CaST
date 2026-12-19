"""Registry selection and cached values must agree across overlapping contexts."""

from contextvars import Context

import numpy as np
import pandas as pd
import pytest

from icg_cast import CalibrationBundle, SimConfig, simulate_cohort
from icg_cast.benchmark.generators import _nonlin_cohort, _nonlin_dyn
from icg_cast.coefficients import (
    CoefficientCard,
    CoefficientRegistry,
    active_registry,
    registry,
    reset_cache,
    save_registry,
    use_registry,
)
from icg_cast.constants import ARCHETYPE_ORDER, KCC_NAMES
from icg_cast.omics import _omics_coefficients
from icg_cast.signatures import _sig_coeffs
from icg_cast.simulator import _arch, _dyn, _sus, noisy_kcc_vector, sample_archetype


@pytest.mark.parametrize(
    ("builder", "attribute", "name"),
    [
        (_dyn, "risk_intercept", "dynamics.latent_risk.intercept"),
        (_sus, "repair_mean", "susceptibility.repair_capacity.mean"),
        (_arch, "kcc_noise_sigma", "archetypes.kcc_noise_sigma"),
        (_omics_coefficients, "tx_noise_sigma", "omics.transcript.noise_sigma"),
        (_sig_coeffs, "gamma_scale", "signatures.background.gamma_scale"),
        (_nonlin_dyn, "risk_intercept", "benchmark.nonlinear_mixhost.dynamics.latent_risk.intercept"),
        (_nonlin_cohort, "dose_min", "benchmark.nonlinear_mixhost.dose.min"),
    ],
)
def test_derived_values_follow_the_registry_in_each_context(builder, attribute, name):
    base = registry()
    value = base.get(name)
    overlay = base.replace_card(name, default_value=value + 1)
    with use_registry(overlay):
        assert getattr(builder(), attribute) == value + 1
        # Enter another session without leaving the first or clearing any cache.
        assert getattr(Context().run(builder), attribute) == value
        assert getattr(builder(), attribute) == value + 1
    assert registry() is base
    assert getattr(builder(), attribute) == value


def test_nested_overrides_restore_previous_registry_after_error():
    base = registry()
    name = "archetypes.kcc_noise_sigma"
    outer = base.replace_card(name, default_value=0.25)
    inner = base.replace_card(name, default_value=0.5)
    with use_registry(outer):
        assert _arch().kcc_noise_sigma == 0.25
        with pytest.raises(RuntimeError, match="interrupted"):
            with use_registry(inner):
                assert _arch().kcc_noise_sigma == 0.5
                raise RuntimeError("interrupted")
        assert active_registry() is outer
        assert _arch().kcc_noise_sigma == 0.25
    assert active_registry() is None
    assert _arch().kcc_noise_sigma == base.get(name)


def test_reset_reloads_default_file_and_rebuilds_cached_values(tmp_path, monkeypatch):
    name = "archetypes.kcc_noise_sigma"
    base = registry()
    path = tmp_path / "custom.yaml"
    custom = CoefficientRegistry(
        [CoefficientCard("archetypes.sample_prior", [1.0]), CoefficientCard(name, 0.25)]
    )
    try:
        with monkeypatch.context() as env:
            env.setenv("ICG_CAST_COEFFICIENTS_PATH", str(path))
            for value in (0.25, 0.5):
                save_registry(custom.replace_card(name, default_value=value), path)
                reset_cache()
                assert registry().get(name) == _arch().kcc_noise_sigma == value
                assert _arch() is _arch()
    finally:
        reset_cache()
    assert _arch().kcc_noise_sigma == base.get(name)


def test_standalone_archetype_helpers_follow_active_registry():
    vector = [0.25] * len(KCC_NAMES)
    overlay = registry().replace_cards(
        [CoefficientCard("archetypes.custom.kcc", vector), CoefficientCard("archetypes.kcc_noise_sigma", 0.0)]
    )
    rng = np.random.default_rng(7)
    with use_registry(overlay):
        assert sample_archetype(rng, prior={"custom": 1.0}) == "custom"
        np.testing.assert_array_equal(noisy_kcc_vector("custom", rng), vector)


@pytest.mark.parametrize("backend", ["python", "vectorized"])
def test_partial_calibration_keeps_registry_kcc_unless_explicitly_overridden(backend):
    name = ARCHETYPE_ORDER[0]
    key = f"archetypes.{name}.kcc"
    overlay = registry().replace_card(key, default_value=[0.25] * len(KCC_NAMES))
    overlay = overlay.replace_card("archetypes.kcc_noise_sigma", default_value=0.0)
    cfg = SimConfig(n=2, months=3, seed=7, archetype_prior={name: 1.0}, simulator_backend=backend)
    with use_registry(overlay):
        point, _ = simulate_cohort(cfg)
        partial, _ = simulate_cohort(cfg, calibration=CalibrationBundle(graph_edges=[]))
        explicit, _ = simulate_cohort(
            cfg, calibration=CalibrationBundle(archetype_kcc={name: [0.5] * len(KCC_NAMES)})
        )
    pd.testing.assert_frame_equal(point, partial)
    column = f"kcc1_{KCC_NAMES[0]}"
    assert partial[column].eq(0.25).all()
    assert explicit[column].eq(0.5).all()
