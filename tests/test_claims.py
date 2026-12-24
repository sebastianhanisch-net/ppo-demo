"""Jede Zahl der README, aus der Karte (deren Zellen test_karte.py stichprobenweise neu rechnet)."""

import math

import pytest

import ppo_constants as C
import ppo_evaluation as ev

MEHRFACH = C.K_WERTE[1:]


def z(name, variante, K, lr=0.1):
    return ev.zelle(name, variante, K, lr)


def beste(name, variante, K):
    return ev.beste_lernrate(name, variante, K)[1]


def paare(name, variante):
    return [(K, beste(name, "ohne", K), beste(name, variante, K)) for K in MEHRFACH]


def test_bestmoegliche_werte():
    assert ev.zahl(ev.karte()["J_stern"]["3×4"]) == "−4,6" and ev.zahl(ev.karte()["J_stern"]["4×8"]) == "−9,2"


def sechs(name, variante, K, lr=0.1, feld="J"):
    """Kleinster und größter Wert über den Karten-Seed und die fünf weiteren."""
    werte = [z(name, variante, K, lr)[feld]] + [w[feld] for w in ev.seeds()["zellen"][ev.schluessel(name, variante, K, lr)].values()]
    assert len(werte) == 6
    return min(werte), max(werte)


def bereich(paar, stellen=0):
    """(von, bis) in der Schreibweise der README: erst der nähere an 0."""
    return f"{ev.zahl(paar[1], stellen)} bis {ev.zahl(paar[0], stellen)}"


def test_viele_durchgaenge_ohne_klemme():
    assert ev.zahl(z("3×4", "ohne", 4)["J_median"]) == "−4,9" and ev.zahl(z("3×4", "ohne", 64)["J_median"], 0) == "−28"
    assert bereich(sechs("3×4", "ohne", 64, feld="J_median")) == "−27 bis −29"
    assert bereich(sechs("3×4", "ohne", 64)) == "−57 bis −76"
    assert bereich(sechs("4×8", "ohne", 4)) == "−19 bis −20"
    assert bereich(sechs("4×8", "ohne", 64)) == "−41 bis −78"


def test_die_klemme_begrenzt_den_schaden():
    assert bereich(sechs("3×4", "klemme", 64), 1) == "−8,6 bis −10,2"
    assert bereich(sechs("3×4", "klemme", 4), 0) == "−5 bis −5"
    assert bereich(sechs("4×8", "klemme", 64)) == "−20 bis −21" and bereich(sechs("4×8", "klemme", 4)) == "−16 bis −19"
    assert bereich(sechs("4×8", "klemme", 64, 0.3)) == "−30 bis −33" and bereich(sechs("4×8", "klemme", 4, 0.3)) == "−19 bis −20"


def test_die_klemme_ist_keine_grenze():
    for name in C.RASTER:
        assert round(100 * z(name, "klemme", 64)["aussen"]) == 27


def test_bei_kleinen_lernraten_ist_die_klemme_nirgends_klar_besser():
    for name in C.RASTER:
        for lr in (0.003, 0.01):
            assert ev.vergleich_karte([(K, z(name, "ohne", K, lr), z(name, "klemme", K, lr)) for K in MEHRFACH])["besser"] == []


@pytest.mark.parametrize("name,erwartet", [("3×4", (15, 4, 17)), ("4×8", (11, 2, 23))])
def test_bei_gleicher_lernrate(name, erwartet):
    zahl = [0, 0, 0]
    for lr in C.LR_WERTE:
        v = ev.vergleich_karte([(K, z(name, "ohne", K, lr), z(name, "klemme", K, lr)) for K in MEHRFACH])
        zahl = [zahl[0] + len(v["besser"]), zahl[1] + len(v["schlechter"]), zahl[2] + len(v["gleich"])]
    assert tuple(zahl) == erwartet and sum(zahl) == 36


def test_mit_passender_lernrate_hilft_die_klemme_am_ende_nicht():
    assert ev.vergleich_karte(paare("3×4", "klemme")) == {"besser": [], "schlechter": [16, 32, 64], "gleich": [2, 4, 8]}
    assert ev.vergleich_karte(paare("4×8", "klemme")) == {"besser": [], "schlechter": [], "gleich": list(MEHRFACH)}
    for K, kleinster, groesster in ((16, 0.06, 0.12), (32, 0.3, 0.55), (64, 0.45, 0.65)):
        ohne = ev.seeds()["zellen"][ev.schluessel("3×4", "ohne", K, ev.beste_lernrate("3×4", "ohne", K)[0])]
        klemme = ev.seeds()["zellen"][ev.schluessel("3×4", "klemme", K, ev.beste_lernrate("3×4", "klemme", K)[0])]
        abstand = [ohne[s]["J"] - klemme[s]["J"] for s in ohne]
        assert len(abstand) == 5 and kleinster <= min(abstand) and max(abstand) <= groesster, (K, abstand)


def test_fruehes_abbrechen():
    for name in C.RASTER:
        assert ev.vergleich_karte(paare(name, "abbruch"))["gleich"] == list(MEHRFACH)
    a = z("3×4", "abbruch", 64)
    assert ev.zahl(a["J"]) == "−6,7" and round(a["genutzt"]) == 30


def _klar_besser_als_einmal(name):
    eins = beste(name, "ohne", 1)
    return [(v, K) for v in C.VARIANTEN for K in MEHRFACH
            if beste(name, v, K)["J"] - eins["J"] > 2 * math.hypot(beste(name, v, K)["J_se"], eins["J_se"])]


def test_lohnt_sich_mehrfach_nutzen():
    assert _klar_besser_als_einmal("3×4") == []
    assert _klar_besser_als_einmal("4×8") == [("klemme", 64)]
    eins, k64 = beste("4×8", "ohne", 1), beste("4×8", "klemme", 64)
    assert (ev.zahl(k64["J"]), ev.zahl(eins["J"])) == ("−15,9", "−18,2")
    a = ev.seeds()["zellen"][ev.schluessel("4×8", "klemme", 64, ev.beste_lernrate("4×8", "klemme", 64)[0])]
    b = ev.seeds()["zellen"][ev.schluessel("4×8", "ohne", 1, ev.beste_lernrate("4×8", "ohne", 1)[0])]
    abstand = [a[s]["J"] - b[s]["J"] for s in a]
    assert (ev.zahl(min(abstand)), ev.zahl(max(abstand))) == ("−0,4", "1,4")
    assert all(a[s]["J"] - b[s]["J"] <= 2 * math.hypot(a[s]["J_se"], b[s]["J_se"]) for s in a)
    kurven = [beste("4×8", v, K)["flaeche"] for v in C.VARIANTEN for K in (4, 8, 16)]
    assert ev.zahl(min(kurven), 0) == "−28" and ev.zahl(max(kurven), 0) == "−24" and ev.zahl(eins["flaeche"], 0) == "−37"


def test_grosses_raster_bleibt_ungeloest():
    gut = [w["gut"] for key, w in ev.karte()["zellen"].items() if key.startswith("4×8")]
    assert max(gut) == pytest.approx(0.12)


def test_bei_64_durchgaengen_liegt_die_wahl_an_der_kleinsten_lernrate():
    for v in ("ohne", "klemme"):
        assert ev.beste_lernrate("3×4", v, 64)[0] == min(C.LR_WERTE)
