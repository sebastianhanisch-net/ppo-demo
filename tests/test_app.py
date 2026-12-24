"""End-to-end Smoke-Test mit AppTest: Start, jeder Button, jeder Regler an beiden Enden, der Schalter „Früh abbrechen“, Permalink."""

import os
from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

import ppo_constants as C
import ppo_evaluation as ev
import ppo_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH)
    for k, v in query.items():
        at.query_params[k] = v
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_app_loads_and_shows_the_numbers_of_the_evaluation():
    at = _fresh_app()
    s = ev.Settings()
    werte = _metrics(at)
    assert werte["Bestmöglich J*"] == ev.zahl(ev.raster(s.raster).J_stern)
    bezug = replace(s, K=1, lr=ev.beste_lernrate(s.raster, "ohne", 1)[0])
    assert werte["J, einmal genutzt"] == ev.zahl(ev.training(bezug, "ohne")["J"])
    assert werte[f"J ohne Klemme, K = {s.K}"] == ev.zahl(ev.training(s, "ohne")["J"])
    assert werte[f"J mit Klemme, K = {s.K}"] == ev.zahl(ev.training(s, "klemme")["J"])
    assert len(at.get("plotly_chart")) == 4          # Lernkurven, zwei Karten, beste Lernrate


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_every_control_at_both_ends_does_not_raise(key):
    spec = P.SETTING_SPECS[key]
    for wert in (spec.lo, spec.hi):
        at = _fresh_app(**{spec.url_param: str(wert).replace("×", "x")})
        assert at.session_state[key] == wert


def test_the_early_stopping_switch_adds_metrics_and_charts():
    at = _fresh_app()
    at.toggle(key="abbruch_an").set_value(True).run(timeout=TIMEOUT)
    assert not at.exception
    assert "Genutzte Durchgänge im Mittel" in _metrics(at)
    assert len(at.get("plotly_chart")) == 6


def test_one_pass_shows_no_comparison_of_reuse():
    at = _fresh_app(k="1")
    assert any("greift die Klemme nie" in i.value for i in at.info)
    assert not any("Mehrfach nutzen" in x.value for x in list(at.success) + list(at.error))


def test_permalink_sets_the_controls():
    at = _fresh_app(k="16", lr="0.03", raster="4x8", eps="0.3", seed="9")
    assert [at.session_state[k] for k in P.SETTING_SPECS] == [16, 0.03, "4×8", 0.3, 9]
    assert "4×8" in C.RASTER
