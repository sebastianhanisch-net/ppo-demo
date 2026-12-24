"""Konstanten: Aufgabe, Verfahren, Regler und Farben."""

# Die Aufgabe (wie in actor-critic-demo)
RUTSCHEN = 0.1
GAMMA = 0.95
LOHN_ZIEL, LOHN_KLIPPE, LOHN_SCHRITT = 10.0, -100.0, -1.0
RASTER = {"3×4": (3, 4), "4×8": (4, 8)}

# Das Verfahren (fest)
UMGEBUNGEN, SCHRITTE = 8, 32          # je Iteration 8 × 32 = 256 echte Schritte
ITERATIONEN = 100
LAMBDA = 0.95
LR_KRITIKER, KRITIKER_DURCHGAENGE = 0.5, 4
MAXLAENGE = 100                        # danach beginnt eine neue Episode
KL_GRENZE = 0.02                       # Reiter „Früh abbrechen“

# Regler
K_WERTE = (1, 2, 4, 8, 16, 32, 64)
LR_WERTE = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
EPS_WERTE = (0.1, 0.2, 0.3, 0.5)
SEED_MAX = 999999
DEFAULT_RASTER, DEFAULT_K, DEFAULT_LR, DEFAULT_EPS, DEFAULT_SEED = "3×4", 4, 0.1, 0.2, 1

LAEUFE_APP = 20                        # Läufe je Variante in der Ansicht
GUT_ABSTAND = 1.0                      # "gut": J höchstens so weit unter J*
KLEIN = 0.5                            # Unterschiede in J darunter nennt ein Verdikt klein, auch wenn sie messbar sind

# Vorberechnete Karte (tools/karte.py)
KARTE_LAEUFE, KARTE_SEED = 100, 777001
KARTE_DATEI = "ppo_karte.json"

VARIANTEN = ("ohne", "klemme", "abbruch")
NAME = {"ohne": "Ohne Klemme", "klemme": "Mit Klemme", "abbruch": "Früh abbrechen"}
FARBE = {"ohne": "#c0504d", "klemme": "#2F6B65", "abbruch": "#4c78a8"}
FARBE_BEZUG = "rgba(120,120,120,0.9)"


def _preset(K=DEFAULT_K, lr=DEFAULT_LR, raster=DEFAULT_RASTER):
    return {"K": K, "lr": lr, "raster": raster, "eps": DEFAULT_EPS, "seed": DEFAULT_SEED}


PRESETS = {
    "Vier Durchgänge": _preset(),
    "Einmal genutzt": _preset(K=1),
    "64 Durchgänge": _preset(K=64),
    "64 Durchgänge, kleine Lernrate": _preset(K=64, lr=0.003),
    "Großes Raster": _preset(K=16, raster="4×8"),
}
PRESET_HELP = {
    "Vier Durchgänge": "Der Ausgangsfall: jeder Stapel viermal, Lernrate 0,1, Raster 3×4.",
    "Einmal genutzt": "Ein Durchgang je Stapel: Die Klemme hat hier keine Wirkung.",
    "64 Durchgänge": "Dieselbe Lernrate, aber jeder Stapel 64-mal. Was passiert ohne Klemme?",
    "64 Durchgänge, kleine Lernrate": "64 Durchgänge mit passend kleiner Lernrate: Braucht es die Klemme dann noch?",
    "Großes Raster": "4×8 und 16 Durchgänge: ein längerer Weg, auf dem 100 Iterationen selten ans Bestmögliche führen.",
}
