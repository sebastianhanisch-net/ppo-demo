"""Plotly-Figuren; alle Achsen fest (fixedrange), damit Touch-Scrollen nicht am Diagramm hängen bleibt."""

import numpy as np
import plotly.graph_objects as go

import ppo_constants as C
from ppo_evaluation import karte, zahl, zelle

LR_TEXT = {lr: f"{lr:g}".replace(".", ",") for lr in C.LR_WERTE}
TIEFE = 30.0                      # die Farbskalen und die J-Achse enden so weit unter J*; Kleineres liegt am Rand


def _fest(fig: go.Figure, hoehe: int) -> go.Figure:
    fig.update_layout(height=hoehe, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def build_kurven(kurven: list[tuple[str, np.ndarray, str, str]], J_stern: float) -> go.Figure:
    """kurven: (Name, mittleres J je Iteration, Farbe, Strichart). J-Achse unten abgeschnitten, damit man die Unterschiede sieht."""
    fig = go.Figure()
    for name, werte, farbe, strich in kurven:
        fig.add_trace(go.Scatter(x=np.arange(len(werte)), y=werte, mode="lines", name=name, line={"color": farbe, "dash": strich},
                                 hovertemplate="Iteration %{x}: J = %{y:.2f}<extra>" + name + "</extra>"))
    fig.add_hline(y=J_stern, line={"color": C.FARBE_BEZUG, "dash": "dot"}, annotation_text=f"bestmöglich J* = {zahl(J_stern)}",
                  annotation_position="top left")
    fig.update_layout(separators=",.", legend={"orientation": "h", "y": -0.25})
    fig.update_xaxes(title="Iteration (je 256 echte Schritte)")
    fig.update_yaxes(title="exakter Wert J", range=[J_stern - TIEFE, J_stern + 4])
    return _fest(fig, 380)


def build_karte(raster: str, variante: str, K_wahl: int, lr_wahl: float) -> go.Figure:
    """Mittleres End-J je Durchgänge (waagerecht) und Lernrate (senkrecht); die gewählte Einstellung ist umrandet."""
    J_stern = karte()["J_stern"][raster]
    z = [[zelle(raster, variante, K, lr)["J"] for K in C.K_WERTE] for lr in C.LR_WERTE]
    text = [[zahl(v, 0) for v in reihe] for reihe in z]
    extra = [[f"Median {zahl(zelle(raster, variante, K, lr)['J_median'])}, gut in {100 * zelle(raster, variante, K, lr)['gut']:.0f} % der Läufe"
              for K in C.K_WERTE] for lr in C.LR_WERTE]
    x = [str(K) for K in C.K_WERTE]
    y = [LR_TEXT[lr] for lr in C.LR_WERTE]
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, text=text, texttemplate="%{text}", customdata=extra, zmin=J_stern - TIEFE, zmax=J_stern, showscale=False,
        colorscale=[[0.0, "#c0504d"], [0.5, "#f2d589"], [1.0, "#2F6B65"]],
        hovertemplate="K = %{x}, Lernrate %{y}: J = %{z:.2f}<br>%{customdata}<extra></extra>"))
    i, j = C.K_WERTE.index(K_wahl), C.LR_WERTE.index(lr_wahl)
    fig.add_shape(type="rect", x0=i - 0.5, x1=i + 0.5, y0=j - 0.5, y1=j + 0.5, line={"color": "#111111", "width": 3})
    fig.update_layout(title=C.NAME[variante], separators=",.")
    fig.update_xaxes(title="Durchgänge K", type="category")
    fig.update_yaxes(title="Lernrate", type="category")
    return _fest(fig, 330)


def build_beste(reihen: dict[str, list[dict]], J_stern: float) -> go.Figure:
    """J gegen K, je Variante mit der für dieses K gewählten Lernrate; Balken = zwei Standardfehler."""
    fig = go.Figure()
    x = [str(K) for K in C.K_WERTE]
    for variante, zellen in reihen.items():
        fig.add_trace(go.Scatter(
            x=x, y=[z["J"] for z in zellen], mode="lines+markers", name=C.NAME[variante], line={"color": C.FARBE[variante]},
            error_y={"type": "data", "array": [2 * z["J_se"] for z in zellen], "thickness": 1},
            hovertemplate="K = %{x}: J = %{y:.2f}<extra>" + C.NAME[variante] + "</extra>"))
    fig.add_hline(y=J_stern, line={"color": C.FARBE_BEZUG, "dash": "dot"}, annotation_text="bestmöglich")
    fig.update_layout(separators=",.", legend={"orientation": "h", "y": -0.3})
    fig.update_xaxes(title="Durchgänge K", type="category")
    fig.update_yaxes(title="J mit gewählter Lernrate")
    return _fest(fig, 340)
