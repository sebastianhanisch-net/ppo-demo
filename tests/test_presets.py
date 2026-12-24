"""Presets: Vollständigkeit, gültige Werte, erstes Preset = Standardeinstellungen; Werte aus der Adresszeile."""

import pytest

import ppo_constants as C
import ppo_evaluation as ev
import ppo_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed_steps():
    for preset in C.PRESETS.values():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert (wert in spec.werte) if spec.werte else (spec.lo <= wert <= spec.hi), (key, wert)


def test_first_preset_equals_the_default_settings():
    erstes = next(iter(C.PRESETS.values()))
    assert ev.Settings(**erstes) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


@pytest.mark.parametrize("key,text,wert", [
    ("K_slider", "16", 16), ("K_slider", "10", 8), ("K_slider", "9999", 64), ("K_slider", "x", None),
    ("lr_slider", "0.09", 0.1), ("lr_slider", "nan", None), ("lr_slider", "-3", 0.003),
    ("raster_wahl", "4x8", "4×8"), ("raster_wahl", "3×4", "3×4"), ("raster_wahl", "5x5", None),
    ("eps_slider", "0.45", 0.5), ("seed_input", "-5", 0), ("seed_input", "12", 12),
])
def test_values_from_the_url_snap_to_allowed_ones(key, text, wert):
    assert P.aus_url(key, text) == wert
