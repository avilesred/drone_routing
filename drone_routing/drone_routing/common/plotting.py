"""Gráficas de rutas y frentes de Pareto (matplotlib, backend sin pantalla)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

from .instance import Instance                        # noqa: E402
from .solution import Solution, node_path             # noqa: E402

C_HUB, C_DEL, C_ST, C_NOFLY = "#1f3a5f", "#2a7f62", "#c47f00", "#c0392b"


def draw_map(ax, inst: Instance, sol: Solution = None, title: str = None, labels: bool = True):
    for P in inst.polygons:
        ax.add_patch(MplPolygon(P, closed=True, facecolor=C_NOFLY, alpha=0.25,
                                edgecolor=C_NOFLY, hatch="//", lw=1.2))
    if sol is not None:
        path = node_path(sol)
        for a, b in zip(path, path[1:]):
            (x1, y1), (x2, y2) = inst.coords[a], inst.coords[b]
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.1, shrinkA=3, shrinkB=3))
    xs = [inst.coords[i][0] for i in inst.deliveries]
    ys = [inst.coords[i][1] for i in inst.deliveries]
    ax.scatter(xs, ys, c=C_DEL, s=28, zorder=3, label="destino")
    sx = [inst.coords[i][0] for i in inst.stations]
    sy = [inst.coords[i][1] for i in inst.stations]
    ax.scatter(sx, sy, c=C_ST, marker="^", s=70, zorder=3, label="estación")
    ax.scatter([inst.coords[0][0]], [inst.coords[0][1]], c=C_HUB, marker="*", s=190, zorder=4, label="hub")
    if labels:
        for i in inst.deliveries:
            ax.annotate(str(i), inst.coords[i], textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def plot_route(inst: Instance, sol: Solution, path: str, title: str = None):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    draw_map(ax, inst, sol, title or f"{inst.name}  d={sol.obj[0]:.0f}  r={sol.obj[1]:.0f}  k={sol.obj[2]}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
