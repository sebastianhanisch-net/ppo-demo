# PPO: Daten mehrfach nutzen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-ppo-demo.streamlit.app/)**

Stück der Reihe **„Reinforcement Learning: Bandit bis Actor-Critic“** (Konzepte-Reihe der Website „Sebastian Hanisch – Operations Research und Machine Learning“). Es setzt an `actor-critic-demo` an: derselbe Lagerroboter im Klippenraster und dieselbe Politik-Tabelle mit gelerntem Kritiker; gelernt wird jetzt in Stapeln (GAE, Adam). Neu ist die Frage, **wie oft man einen Stapel Erfahrung zum Lernen benutzen darf** und was dabei die **Klemme** von PPO bewirkt (Proximal Policy Optimization, Schulman u. a. 2017).

## Kernfrage

PPO sammelt Erfahrung und lernt mehrmals daraus (in **Durchgängen**). Je öfter, desto weiter kann sich die Politik von der entfernen, mit der die Daten entstanden sind. Die Klemme nimmt einer Stichprobe den Antrieb, sobald das Verhältnis neu zu alt in der Richtung, in die ihr Vorteil zieht, aus 1 ± ε heraus ist. Was leistet sie?

## Modell

- **Aufgabe:** Klippenraster 3×4 oder 4×8, Start unten links, Ziel unten rechts, dazwischen die Klippe. Schritt −1, Klippe −100 und zurück an den Start, Ziel +10. Mit Wahrscheinlichkeit 0,1 rutscht der Roboter quer. Diskontfaktor γ = 0,95.
- **Lerner:** Politik als Softmax-Tabelle, Kritiker als Wertetabelle. Je Iteration 8 Stränge zu 32 Schritten, Vorteile mit GAE (λ = 0,95), je Stapel normiert, dann K Schritte mit Adam auf dem ganzen Stapel. 100 Iterationen, also 25 600 echte Schritte.
- **Maß:** der **exakt berechnete** Wert J der Politik vom Start (höher ist besser), nicht der gewürfelte Ertrag. Bestmöglich J* = −4,6 (3×4) und −9,2 (4×8).

Formeln im 📐-Abschnitt der App.

## Methodik

Drei Varianten: **ohne Klemme**, **mit Klemme** (ε = 0,2) und **früh abbrechen** (ohne Klemme, die Durchgänge enden bei mittlerer KL-Divergenz über 0,02; das ist nicht Teil der PPO-Arbeit).

Die Zahlen unten stammen aus der vorberechneten Karte `ppo_karte.json` (`tools/karte.py`): beide Raster, K ∈ {1, 2, 4, 8, 16, 32, 64}, sechs Lernraten von 0,003 bis 1, je Zelle 100 Läufe mit dem Zufalls-Seed 777001. „Passende Lernrate“ heißt: je Variante und K die unter den sechs, die auf **20 eigenen Abstimmläufen** (anderer Zufalls-Seed) das höchste mittlere J hatte; berichtet werden die 100 Messläufe. „Klar“ heißt: Unterschied größer als zwei Standardfehler.

Weil einige Mittelwerte stark am Zufall hängen, sind die wichtigsten Zellen mit **fünf weiteren Seeds** nachgerechnet (`ppo_seeds.json`, `tools/seeds.py`). „Sechs Seeds“ heißt unten: der Karten-Seed und diese fünf.

## Befunde (gemessen, keine Behauptungen)

| Frage | Befund (Test in `tests/test_claims.py`) |
|---|---|
| Was passiert bei Lernrate 0,1 ohne Klemme, wenn man 64-mal statt 4-mal nutzt? | 3×4: Im Median fällt J von −4,9 auf −28 (sechs Seeds: −27 bis −29). Das Mittel fällt weit stärker, auf −57 bis −76, weil einzelne Läufe abstürzen. 4×8: im Mittel von −19 bis −20 auf −41 bis −78. (`test_viele_durchgaenge_ohne_klemme`) |
| Verhindert die Klemme das? | Sie begrenzt den Schaden. 3×4: −8,6 bis −10,2 statt etwa −5 bei 4 Durchgängen. 4×8: −20 bis −21 statt −16 bis −19; bei Lernrate 0,3 dagegen −30 bis −33 statt −19 bis −20. (`test_die_klemme_begrenzt_den_schaden`) |
| Hält die Klemme die Verhältnisse in 1 ± ε? | Nein: Bei Lernrate 0,1 und 64 Durchgängen liegen nach dem Lernen auf einem Stapel rund 27 % außerhalb (Karten-Seed). (`test_die_klemme_ist_keine_grenze`) |
| Hilft die Klemme bei gleicher Lernrate? | Bei großen Lernraten oft, bei 0,003 und 0,01 nirgends klar. Über alle sechs Lernraten und sechs K > 1: auf 3×4 klar besser in 15, klar schlechter in 4, ohne klaren Unterschied in 17 von 36 Fällen; auf 4×8 11, 2 und 23 (Karten-Seed). (`test_bei_gleicher_lernrate`) |
| Hilft sie, wenn jede Variante ihre passende Lernrate bekommt? | **Am Ende nicht.** 3×4: klar besser bei keinem K, klar schlechter bei 3 (K = 16, 32, 64), ohne klaren Unterschied bei 3. Die Abstände sind klein bei K = 16 (etwa 0,1) und größer bei 32 und 64 (0,3 bis 0,6); mit allen sechs Seeds liegt die Klemme dort hinten. 4×8: bei allen 6 ohne klaren Unterschied (Karten-Seed). (`test_mit_passender_lernrate_hilft_die_klemme_am_ende_nicht`) |
| Und das frühe Abbrechen? | Mit passender Lernrate auf beiden Rastern bei allen 6 K ohne klaren Unterschied zu „ohne Klemme“. Bei Lernrate 0,1 und höchstens 64 Durchgängen auf 3×4: −6,7 bei im Mittel 30 genutzten Durchgängen, die Klemme −10,2 (Karten-Seed). (`test_fruehes_abbrechen`) |
| Lohnt es überhaupt, Daten mehrfach zu nutzen (passende Lernraten, gegen K = 1)? | **Am Ende ist das hier nicht belegt.** 3×4: keine Variante mit K > 1 ist klar besser. 4×8: eine Zelle überschreitet beim Karten-Seed die Grenze (Klemme, K = 64: −15,9 gegen −18,2), mit den fünf weiteren Seeds keine (Unterschied −0,4 bis +1,4). Auf 4×8 liegt die Lernkurve bei 4, 8 und 16 Durchgängen aber im Mittel über das Training deutlich höher (−24 bis −28 gegen −37, Karten-Seed). (`test_lohnt_sich_mehrfach_nutzen`) |

**Kurz:** Die Klemme ist ein Gurt, kein Motor. Sie fängt eine zu große Lernrate meist zum Teil ab; wo die Lernrate passt, war am Ende (J nach 100 Iterationen) kein Vorteil zu sehen.

## Ehrliche Grenzen

- **Tabelle statt Netz.** Effekte, die an neuronalen Netzen hängen, zeigt die Demo nicht.
- **Ganzer Stapel, keine weiteren Kniffe.** PPO lernt sonst auf Teilstapeln, und verbreitete Umsetzungen haben weitere Kniffe. Engstrom u. a. (2020) finden auf ihren Aufgaben, dass der größte Teil von PPOs Vorsprung vor TRPO aus solchen Kniffen stammt; ohne Klemme, aber mit ihnen und gut abgestimmt, lag PPO bei ihnen oft gleichauf.
- **Auf 4×8 ist die Aufgabe im Budget nicht gelöst:** In keiner Zelle enden mehr als 12 % der Läufe innerhalb von 1 an J*. Die Mittel werden dort von Läufen geprägt, die weit zurückbleiben. (`test_grosses_raster_bleibt_ungeloest`)
- **Sechs Lernraten.** „Passend“ heißt passend unter diesen; bei 64 Durchgängen auf 3×4 liegt die Wahl ohne und mit Klemme an der kleinsten.
- **Andere Aufgaben, ein längeres Training oder andere Werte für ε** können das Bild ändern. ε = 0,2 ist der Wert, mit dem die PPO-Arbeit auf ihren sieben Aufgaben am besten abschnitt (dort schnitt der Lauf ohne Klemme und ohne Strafe deutlich schlechter ab).
- TRPO wird nicht gebaut.

## Befunde und Korrekturen gegenüber dem Plan

Fragen und Schwellen waren vor der Vormessung festgelegt; die Vergleiche bei fester Lernrate 0,1 kamen danach hinzu. Gegenüber dem Einzelplan hat sich geändert:

- Der Plan sagte „mehrfach nutzen lohnt am Ende auf keinem Raster“. Mit der feineren Karte überschreitet auf 4×8 eine Zelle die Grenze; mit anderen Seeds wiederholt sich das nicht.
- Der Bezug „einmal genutzt“ bekommt seine **eigene** passende Lernrate. Mit derselben Lernrate wie der Vergleichslauf sähe das Mehrfachnutzen bei kleinen Lernraten viel besser aus, als es ist.

## Tests

`pytest tests/ -v`: Kern gegen Handrechnung und gegen dasselbe Training in reinem Python (`tests/test_oracle_ppo.py`), Gradient gegen Differenzenquotienten, exakte Bewertung gegen wiederholtes Einsetzen, Randfälle, Verdikte, Presets, Layout, AppTest, Karte (ausgewählte Zellen neu gerechnet) und die Ergebniszahlen dieser README (`tests/test_claims.py`). Zufall kommt aus SplitMix64, `exp` und `log` sind im Kern aus Grundrechenarten gebaut.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `ppo_algorithm.py` | PPO mit den drei Varianten |
| `ppo_scenario.py` | Klippenraster, Ziehtabellen, exakte Bewertung |
| `ppo_rng.py` | SplitMix64 |
| `ppo_evaluation.py` | Kennzahlen, Verdikte, Zugriff auf die Karte |
| `ppo_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `ppo_constants.py` | Aufgabe, Verfahren, Regler, Presets |
| `ppo_presets.py`, `ppo_layout.py` | Permalink, Schnellstart, fester Kopf |
| `ppo_karte.json`, `tools/karte.py` | vorberechnete Karte und ihr Erzeuger |
| `ppo_seeds.json`, `tools/seeds.py` | wichtige Zellen mit fünf weiteren Seeds |
| `tests/` | siehe oben |

## Bewusst nicht umgesetzt

TRPO, neuronale Netze, Teilstapel, die weiteren Kniffe üblicher Umsetzungen, die KL-Strafe aus der PPO-Arbeit.

## Literatur

- Schulman, Wolski, Dhariwal, Radford, Klimov (2017): *Proximal Policy Optimization Algorithms*, arXiv:1707.06347.
- Engstrom, Ilyas, Santurkar, Tsipras, Janoos, Rudolph, Madry (2020): *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*, ICLR 2020, arXiv:2005.12729.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Reinforcement Learning: Bandit bis Actor-Critic](https://sebastianhanisch.net/konzepte-reinforcement-learning.html).
