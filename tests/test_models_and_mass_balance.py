"""Tests for domain model invariants, physical bounds, and JSON serialization."""

from __future__ import annotations

import json
import pytest

from elutria.models import (
    ChromatographyConfig,
    ChromatographySpecies,
    FaultScenario,
    LyophilizationConfig,
    PlantConfig,
    TFFConfig,
    ViralReactorConfig,
    build_default_plant_config,
    to_serializable,
)


def test_default_plant_config_validates_all_fault_scenarios() -> None:
    """Every FaultScenario preset produces a self-consistent validated PlantConfig."""
    for fault in FaultScenario:
        cfg = build_default_plant_config(fault=fault, seed=7)
        cfg.validate()
        assert cfg.fault == fault


def test_chromatography_config_rejects_invalid_bounds() -> None:
    """Invalid porosity, column count, or inverted elution salt raises ValueError."""
    with pytest.raises(ValueError):
        ChromatographyConfig(n_columns=2).validate()
    with pytest.raises(ValueError):
        ChromatographyConfig(porosity_total=0.99).validate()
    with pytest.raises(ValueError):
        ChromatographyConfig(load_modulator_m=0.8, elute_modulator_m=0.5).validate()
    with pytest.raises(ValueError):
        ChromatographySpecies("bad", -1.0, 150.0, 1.0, 2.0, 1.0, 0.05).validate()


def test_viral_tff_and_lyo_config_validators() -> None:
    """Physical boundary guards trigger cleanly on invalid Viral, TFF, and Lyo configs."""
    with pytest.raises(ValueError):
        ViralReactorConfig(coil_diameter_m=0.005, tube_diameter_m=0.012).validate()
    with pytest.raises(ValueError):
        ViralReactorConfig(target_ph=1.5).validate()
    with pytest.raises(ValueError):
        TFFConfig(initial_mab_g_l=60.0, uf1_target_g_l=40.0).validate()
    with pytest.raises(ValueError):
        TFFConfig(tmp_bar=8.0).validate()
    with pytest.raises(ValueError):
        LyophilizationConfig(vial_outer_area_m2=1.0e-4, vial_inner_area_m2=3.0e-4).validate()
    with pytest.raises(ValueError):
        PlantConfig(gtin14="12345").validate()


def test_to_serializable_round_trip() -> None:
    """PlantConfig converts cleanly to strict ASCII JSON without error."""
    cfg = build_default_plant_config()
    payload = to_serializable(cfg)
    encoded = json.dumps(payload, ensure_ascii=True)
    decoded = json.loads(encoded)
    assert decoded["batch_id"] == cfg.batch_id
    assert decoded["fault"] == "normal"
    assert len(decoded["chromatography"]["species"]) == 3
