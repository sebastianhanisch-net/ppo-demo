"""PPO: Daten mehrfach nutzen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Lauffähig mit: streamlit run app.py
"""

from dataclasses import replace

import streamlit as st

import ppo_constants as C
import ppo_evaluation as ev
from ppo_layout import dunkles_design, kopf_css
from ppo_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from ppo_visualization import LR_TEXT, build_beste, build_karte, build_kurven

st.set_page_config(page_title="PPO – Sebastian Hanisch", page_icon="🔁", layout="wide")


@st.cache_data(show_spinner=False)
def _training(settings, variante, K=None):
    return ev.training(settings, variante, K=K)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ppo_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔁 PPO: Daten mehrfach nutzen")
st.markdown(
    """
**PPO** (Proximal Policy Optimization) sammelt ein Stück Erfahrung und lernt daraus **mehrmals** (in **Durchgängen**). Das soll echte Schritte sparen,
birgt aber ein Risiko: Die Politik entfernt sich weit von der, mit der die Daten entstanden sind. Die **Klemme** soll das bremsen. Diese Demo misst,
was sie leistet, an einem Lagerroboter mit einer Politik als Tabelle. Alle Daten sind erzeugt.
"""
)
st.caption(
    "Setzt an **Actor-Critic** an (Reinforcement-Learning-Reihe): derselbe Roboter und dieselbe Politik-Tabelle mit gelerntem Kritiker; "
    "gelernt wird jetzt in Stapeln. Die Frage ist, wie oft man einen Stapel Erfahrung benutzen darf."
)

with st.expander("So funktioniert PPO", expanded=True):
    st.markdown(
        r"""
1. **Sammeln:** Die aktuelle Politik läuft ein Stück (hier 8 Stränge zu je 32 Schritten).
2. **Bewerten:** Ein gelernter Kritiker schätzt für jeden Schritt den **Vorteil** $A$: War die Aktion besser oder schlechter als üblich?
3. **Lernen, $K$-mal auf demselben Stapel:** Die Politik wird so verschoben, dass $r\cdot A$ steigt, mit $r = \pi_{\text{neu}}(a|s)\,/\,\pi_{\text{alt}}(a|s)$.
4. **Die Klemme:** Statt $r\cdot A$ zählt $\min\big(r A,\ \mathrm{clip}(r, 1-\varepsilon, 1+\varepsilon)\,A\big)$. Ist eine gute Aktion schon um mehr
   als $\varepsilon$ wahrscheinlicher geworden (oder eine schlechte entsprechend unwahrscheinlicher), treibt diese Stichprobe nicht weiter.
   Eine harte Grenze ist das nicht: $r$ kann trotzdem außerhalb landen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()
    st.header("⚙️ Einstellungen")
    K = st.select_slider("Durchgänge K", options=list(C.K_WERTE), key="K_slider",
                         help="So oft wird derselbe Stapel Erfahrung zum Lernen benutzt.")
    lr = st.select_slider("Lernrate der Politik", options=list(C.LR_WERTE), key="lr_slider", format_func=lambda x: LR_TEXT[x],
                          help="Schrittweite von Adam. Der Kritiker hat eine feste eigene Lernrate.")
    raster_name = st.radio("Raster", options=list(C.RASTER), key="raster_wahl", horizontal=True,
                           help="4×8 ist länger und in 100 Iterationen deutlich schwerer.")
    with st.expander("Weitere Einstellungen"):
        eps = st.select_slider("Klemmbreite ε", options=list(C.EPS_WERTE), key="eps_slider", format_func=lambda x: f"{x:g}".replace(".", ","),
                               help="0,2 schnitt in der PPO-Arbeit beim Vergleich auf sieben Steuerungsaufgaben am besten ab.")
        seed = st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1)
        st.button("🎲 Neue Läufe würfeln", width="stretch", on_click=randomize_seed)

sync_query_params({"K_slider": int(K), "lr_slider": float(lr), "raster_wahl": raster_name, "eps_slider": float(eps), "seed_input": int(seed)})

settings = ev.Settings(raster_name, int(K), float(lr), float(eps), int(seed))
J_stern = ev.raster(raster_name).J_stern
lr_einmal = ev.beste_lernrate(raster_name, "ohne", 1)[0]          # der Bezug bekommt die für ihn passende Lernrate
with st.spinner(f"Trainiert {C.LAEUFE_APP} Läufe je Variante ..."):
    einmal = _training(replace(settings, K=1, lr=lr_einmal), "ohne")
    ohne = _training(settings, "ohne")
    klemme = _training(settings, "klemme")

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Was bewirkt die Klemme hier?")
spalten = st.columns(4)
spalten[0].metric("Bestmöglich J*", ev.zahl(J_stern))
spalten[1].metric("J, einmal genutzt", ev.zahl(einmal["J"]),
                  help=f"K = 1 mit der dafür passenden Lernrate {LR_TEXT[lr_einmal]}, unabhängig vom Lernratenregler.")
spalten[2].metric(f"J ohne Klemme, K = {K}", ev.zahl(ohne["J"]))
spalten[3].metric(f"J mit Klemme, K = {K}", ev.zahl(klemme["J"]))
kurven = [(f"Einmal genutzt (Lernrate {LR_TEXT[lr_einmal]})", einmal["kurve"], C.FARBE_BEZUG, "dash"),
          (f"Ohne Klemme, K = {K}", ohne["kurve"], C.FARBE["ohne"], "solid"),
          (f"Mit Klemme, K = {K}", klemme["kurve"], C.FARBE["klemme"], "solid")]
st.plotly_chart(build_kurven(kurven, J_stern), width="stretch", key="kurven")
st.caption(
    f"J ist der **exakt berechnete** erwartete Ertrag der Politik vom Start (höher ist besser), gemittelt über {C.LAEUFE_APP} Läufe. "
    "Am unteren Rand ist die Achse abgeschnitten. Die Karten weiter unten rechnen mit mehr Läufen; wo einzelne Läufe weit zurückfallen, "
    "weichen die Mittel deshalb deutlich voneinander ab."
)
art, text = ev.urteil_klemme(int(K), ohne, klemme)
getattr(st, art)(text)
if int(K) > 1:
    spalte_ohne, spalte_klemme = st.columns(2)
    for spalte, werte, name in ((spalte_ohne, ohne, "Ohne Klemme"), (spalte_klemme, klemme, "Mit Klemme")):
        art, text = ev.urteil_wiederverwendung(int(K), einmal, werte, name, f"einmal genutzt (Lernrate {LR_TEXT[lr_einmal]})")
        getattr(spalte, art)(text)
st.caption(
    f"Nach dem Lernen auf einem Stapel liegen im Mittel {ev.zahl(100 * ohne['aussen'])} % (ohne) bzw. {ev.zahl(100 * klemme['aussen'])} % "
    f"(mit Klemme) der Verhältnisse r außerhalb von 1 ± ε."
)

st.markdown("---")

# --- Karte ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Und wenn die Lernrate passt?")
st.markdown(
    f"Die Karten zeigen das mittlere J am Ende für jede Zahl der Durchgänge und jede Lernrate, **vorab gerechnet** mit je {C.KARTE_LAEUFE} Läufen, "
    "ε = 0,2 und einem festen Zufalls-Seed. Der schwarze Rahmen markiert Ihre Einstellung. Die Regler ε und Zufalls-Seed wirken hier nicht."
)
links, rechts = st.columns(2)
links.plotly_chart(build_karte(raster_name, "ohne", int(K), float(lr)), width="stretch", key="karte_ohne")
rechts.plotly_chart(build_karte(raster_name, "klemme", int(K), float(lr)), width="stretch", key="karte_klemme")

beste = {v: [ev.beste_lernrate(raster_name, v, k)[1] for k in C.K_WERTE] for v in ("ohne", "klemme")}
st.markdown("**Je Zahl der Durchgänge die passende Lernrate** (gewählt auf eigenen Abstimmläufen, gemessen auf anderen):")
st.plotly_chart(build_beste(beste, J_stern), width="stretch", key="beste")
paare = [(k, beste["ohne"][i], beste["klemme"][i]) for i, k in enumerate(C.K_WERTE) if k > 1]
art, text = ev.urteil_karte(ev.vergleich_karte(paare), raster_name)
getattr(st, art)(text)

st.markdown("---")

# --- Früh abbrechen -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Früh abbrechen statt klemmen")
st.markdown(
    f"Eine andere Bremse: ohne Klemme lernen, aber die Durchgänge beenden, sobald sich die Politik im Mittel zu weit von der alten entfernt hat "
    f"(mittlere KL-Divergenz über {f'{C.KL_GRENZE:g}'.replace('.', ',')}). Das steht **nicht** in der PPO-Arbeit; sie beschreibt als Alternative "
    "zur Klemme eine Strafe auf die KL-Divergenz."
)
if st.toggle("Diesen Vergleich rechnen", key="abbruch_an"):
    abbruch = _training(settings, "abbruch")
    a, b = st.columns(2)
    a.metric(f"J mit frühem Abbruch, höchstens K = {K}", ev.zahl(abbruch["J"]))
    b.metric("Genutzte Durchgänge im Mittel", ev.zahl(abbruch["genutzt"]))
    st.plotly_chart(build_kurven([kurven[1], kurven[2], ("Früh abbrechen", abbruch["kurve"], C.FARBE["abbruch"], "solid")], J_stern),
                    width="stretch", key="kurven_abbruch")
    st.plotly_chart(build_karte(raster_name, "abbruch", int(K), float(lr)), width="stretch", key="karte_abbruch")

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme dieser Demo | Was außerhalb gilt |
|---|---|
| **Politik als Tabelle** | PPO wird meist mit neuronalen Netzen benutzt. Effekte, die am Netz hängen, zeigt diese Demo nicht. |
| **Ganzer Stapel, keine weiteren Kniffe** | PPO lernt sonst auf Teilstapeln, und verbreitete Umsetzungen haben weitere Kniffe (Lernrate schrittweise senken, Gradienten begrenzen u. a.). Nach Engstrom u. a. (2020) stammt der größte Teil von PPOs Vorsprung vor TRPO aus solchen Kniffen; ohne Klemme, aber mit ihnen und gut abgestimmt, lag PPO bei ihnen oft gleichauf. |
| **Kleines Raster, 100 Iterationen** | Auf 4×8 erreicht in diesem Rahmen kaum ein Lauf das Bestmögliche. Andere Aufgaben und längeres Training können das Bild ändern. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben** ist ein MDP mit Zuständen $s$, vier Aktionen $a$ und Diskontfaktor $\gamma = 0{,}95$; **gesucht** eine Politik $\pi_\theta(a|s)$ mit hohem
Wert $J(\theta) = V^{\pi_\theta}(s_{\text{Start}})$.

| Symbol | Bedeutung |
|---|---|
| $\pi_\theta(a\|s) = \operatorname{softmax}(\theta_s)_a$ | Politik als Tabelle |
| $\pi_{\text{alt}}$ | Politik, mit der der Stapel gesammelt wurde |
| $r_t = \pi_\theta(a_t\|s_t) / \pi_{\text{alt}}(a_t\|s_t)$ | Verhältnis neu zu alt |
| $A_t$ | geschätzter Vorteil (GAE, $\lambda = 0{,}95$), je Stapel auf Mittel 0 und Streuung 1 gebracht |
| $\varepsilon$ | Klemmbreite |

**Ohne Klemme** wird $L(\theta) = \frac1N \sum_t r_t A_t$ erhöht, **mit Klemme** (Schulman u. a. 2017, Gleichung 7)

$$L^{\text{CLIP}}(\theta) = \frac1N \sum_t \min\big(r_t A_t,\ \mathrm{clip}(r_t,\,1-\varepsilon,\,1+\varepsilon)\,A_t\big),$$

jeweils mit $K$ Schritten von Adam auf demselben Stapel. **Früh abbrechen** beendet die Schritte, sobald
$\frac1N\sum_t \mathrm{KL}\big(\pi_{\text{alt}}(\cdot|s_t)\,\|\,\pi_\theta(\cdot|s_t)\big) > 0{,}02$.

Der Kritiker ist eine Tabelle $V(s)$, die nach jedem Stapel viermal um die Hälfte des mittleren Fehlers je Zustand nachgezogen wird. Der angezeigte Wert
$J$ wird nicht geschätzt, sondern aus $(I - \gamma P_\pi)\,v = r_\pi$ berechnet.

**Literatur.** Schulman, Wolski, Dhariwal, Radford, Klimov (2017): *Proximal Policy Optimization Algorithms*, arXiv:1707.06347.
Engstrom, Ilyas, Santurkar, Tsipras, Janoos, Rudolph, Madry (2020): *Implementation Matters in Deep Policy Gradients*, ICLR 2020, arXiv:2005.12729.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Reinforcement Learning: Bandit bis Actor-Critic](https://sebastianhanisch.net/konzepte-reinforcement-learning.html)."
)
