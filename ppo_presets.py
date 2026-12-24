"""Permalink, Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import ppo_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object
    hi: object
    werte: tuple | None = None          # feste Stufen (Auswahlregler); sonst gilt der Bereich lo..hi


def _stufen(url_param, caster, default, werte):
    return SettingSpec(url_param, caster, default, werte[0], werte[-1], tuple(werte))


SETTING_SPECS = {
    "K_slider": _stufen("k", int, C.DEFAULT_K, C.K_WERTE),
    "lr_slider": _stufen("lr", float, C.DEFAULT_LR, C.LR_WERTE),
    "raster_wahl": _stufen("raster", str, C.DEFAULT_RASTER, tuple(C.RASTER)),
    "eps_slider": _stufen("eps", float, C.DEFAULT_EPS, C.EPS_WERTE),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"K": "K_slider", "lr": "lr_slider", "raster": "raster_wahl", "eps": "eps_slider", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def aus_url(state_key: str, text: str):
    """Wert aus der Adresszeile: auf den Bereich begrenzen bzw. auf die nächste Stufe einrasten; None, wenn unlesbar."""
    spec = SETTING_SPECS[state_key]
    if state_key == "raster_wahl":
        wert = text.replace("x", "×")
        return wert if wert in spec.werte else None
    try:
        wert = spec.caster(text)
    except (ValueError, TypeError):
        return None
    if wert != wert:                    # NaN
        return None
    if spec.werte is not None:
        return min(spec.werte, key=lambda w: abs(w - wert))
    return min(max(spec.lo, wert), spec.hi)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = aus_url(state_key, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value).replace("×", "x")
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispiel laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
