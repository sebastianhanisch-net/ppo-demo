"""Rechnet die Karte Lernrate × Durchgänge für beide Raster und alle Varianten und schreibt ppo_karte.json.

Je Zelle: 100 Messläufe (Zufalls-Seed 777001) und 20 eigene Abstimmläufe (Zufalls-Seed 20261224), aus denen die App die beste Lernrate
wählt. Dauer: je nach Rechner 10 bis 30 Minuten auf mehreren Kernen.

Aufruf: python tools/karte.py [Prozesse]
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ppo_algorithm as A  # noqa: E402
import ppo_constants as C  # noqa: E402
import ppo_evaluation as ev  # noqa: E402

ABSTIMM_SEED, ABSTIMM_LAEUFE = 20261224, 20


def aufgaben():
    for name in C.RASTER:
        for variante in C.VARIANTEN:
            for K in C.K_WERTE:
                if K == 1 and variante != "ohne":
                    continue
                for lr in C.LR_WERTE:
                    yield name, variante, K, lr


def rechne(aufgabe):
    name, variante, K, lr = aufgabe
    m = ev.raster(name)
    einstellung = A.Einstellung(variante=variante, K=K, lr=lr)
    werte = ev.kennzahlen(m, A.lauf(m, einstellung, C.KARTE_SEED, C.KARTE_LAEUFE))
    werte["J_abstimmung"] = float(A.lauf(m, einstellung, ABSTIMM_SEED, ABSTIMM_LAEUFE)["J"][:, -1].mean())
    return ev.schluessel(name, variante, K, lr), {k: round(v, 6) for k, v in werte.items()}


def main():
    prozesse = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    alle = sorted(aufgaben(), key=lambda a: -a[2])       # große K zuerst, das verteilt die Last besser
    zellen, t0 = {}, time.time()
    with Pool(prozesse) as pool:
        for i, (key, werte) in enumerate(pool.imap_unordered(rechne, alle), 1):
            zellen[key] = werte
            if i % 20 == 0 or i == len(alle):
                print(f"{i}/{len(alle)} Zellen, {time.time() - t0:.0f} s", flush=True)
    daten = {"seed": C.KARTE_SEED, "laeufe": C.KARTE_LAEUFE, "abstimm_seed": ABSTIMM_SEED, "abstimm_laeufe": ABSTIMM_LAEUFE,
             "iterationen": C.ITERATIONEN, "J_stern": {n: round(ev.raster(n).J_stern, 6) for n in C.RASTER},
             "zellen": dict(sorted(zellen.items()))}
    ziel = Path(__file__).resolve().parent.parent / C.KARTE_DATEI
    ziel.write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"geschrieben: {ziel.name}", flush=True)


if __name__ == "__main__":
    main()
