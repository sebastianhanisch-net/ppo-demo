"""Wie stark hängen die wichtigsten Zahlen am Zufalls-Seed? Ausgewählte Zellen mit fünf weiteren Seeds (je 100 Läufe).

Schreibt ppo_seeds.json. Aufruf: python tools/seeds.py [Prozesse]
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ppo_algorithm as A  # noqa: E402
import ppo_constants as C  # noqa: E402
import ppo_evaluation as ev  # noqa: E402

SEEDS = (1001, 1002, 1003, 1004, 1005)


def zellen():
    for name in C.RASTER:
        for variante in ("ohne", "klemme"):
            for K in (4, 64):
                yield name, variante, K, 0.1
    yield "4×8", "klemme", 4, 0.3
    yield "4×8", "klemme", 64, 0.3
    # die Vergleiche mit passender Lernrate, auf die sich die README stützt
    yield "4×8", "ohne", 1, ev.beste_lernrate("4×8", "ohne", 1)[0]
    yield "4×8", "klemme", 64, ev.beste_lernrate("4×8", "klemme", 64)[0]
    for K in (16, 32, 64):
        for variante in ("ohne", "klemme"):
            yield "3×4", variante, K, ev.beste_lernrate("3×4", variante, K)[0]


def rechne(aufgabe):
    (name, variante, K, lr), seed = aufgabe
    m = ev.raster(name)
    werte = ev.kennzahlen(m, A.lauf(m, A.Einstellung(variante=variante, K=K, lr=lr), seed, C.KARTE_LAEUFE))
    return ev.schluessel(name, variante, K, lr), seed, {k: round(werte[k], 6) for k in ("J", "J_se", "J_median")}


def main():
    prozesse = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    aufgaben = [(z, s) for z in dict.fromkeys(zellen()) for s in SEEDS]
    ergebnis: dict = {}
    with Pool(prozesse) as pool:
        for key, seed, werte in pool.imap_unordered(rechne, aufgaben):
            ergebnis.setdefault(key, {})[str(seed)] = werte
    daten = {"seeds": list(SEEDS), "laeufe": C.KARTE_LAEUFE,
             "zellen": {k: dict(sorted(v.items())) for k, v in sorted(ergebnis.items())}}
    ziel = Path(__file__).resolve().parent.parent / "ppo_seeds.json"
    ziel.write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"geschrieben: {ziel.name}, {len(aufgaben)} Läufe-Pakete", flush=True)


if __name__ == "__main__":
    main()
