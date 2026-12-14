"""Generador de instancias .json reproducibles.

Mapa de 100 x 100 con el hub en el centro, N destinos, M estaciones de recarga y
P zonas no-fly convexas. Los pesos de cada arista son el vector
<distancia, riesgo, consumo de batería>:

* distancia: euclídea;
* riesgo: distancia x (0.1 + densidad media de riesgo a lo largo del segmento),
  con focos gaussianos de población y cercanía a las zonas no-fly;
* consumo: distancia x (0.9 + 0.5 |cos(ángulo - dirección del viento)|) con ruido.

Uso:  python scripts/generate_instances.py [--out data/instances]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.decode import nn_permutation, pareto_decode          # noqa: E402
from common.geometry import convex_hull, point_polygon_distance  # noqa: E402
from common.instance import instance_from_dict                   # noqa: E402

AREA = 100.0
CLEARANCE = 2.5


def _random_polygon(rng, cx, cy, radius):
    k = rng.randint(5, 8)
    pts = []
    for a in sorted(rng.uniform(0, 2 * math.pi) for _ in range(k)):
        rad = radius * rng.uniform(0.65, 1.0)
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    hull = convex_hull(pts)
    return [pts[i] for i in hull]


def build_instance(n_deliveries: int, n_stations: int, n_polygons: int, seed: int,
                   battery: float = 160.0, name: str = None) -> dict:
    rng = random.Random(seed)
    hub = (AREA / 2, AREA / 2)

    # --- zonas no-fly (convexas, alejadas del hub y entre sí)
    polys = []
    tries = 0
    while len(polys) < n_polygons and tries < 5000:
        tries += 1
        radius = rng.uniform(8, 13)
        cx = rng.uniform(radius + 6, AREA - radius - 6)
        cy = rng.uniform(radius + 6, AREA - radius - 6)
        if math.hypot(cx - hub[0], cy - hub[1]) < radius + 12:
            continue
        if any(math.hypot(cx - px, cy - py) < radius + pr + 8 for (px, py, pr, _) in polys):
            continue
        polys.append((cx, cy, radius, _random_polygon(rng, cx, cy, radius)))
    polygons = [p[3] for p in polys]

    def free(pt, margin=CLEARANCE):
        return all(point_polygon_distance(pt, P) >= margin for P in polygons)

    # --- destinos
    deliveries = []
    while len(deliveries) < n_deliveries:
        pt = (rng.uniform(5, AREA - 5), rng.uniform(5, AREA - 5))
        if not free(pt) or math.hypot(pt[0] - hub[0], pt[1] - hub[1]) < 6:
            continue
        if any(math.hypot(pt[0] - q[0], pt[1] - q[1]) < 5 for q in deliveries):
            continue
        deliveries.append(pt)

    # --- estaciones: muestreo por farthest-point sobre candidatos libres
    cands = []
    while len(cands) < 400:
        pt = (rng.uniform(5, AREA - 5), rng.uniform(5, AREA - 5))
        if free(pt):
            cands.append(pt)
    stations = [min(cands, key=lambda q: math.hypot(q[0] - hub[0], q[1] - hub[1]) - rng.uniform(0, 25))]
    while len(stations) < n_stations:
        stations.append(max(cands, key=lambda q: min(math.hypot(q[0] - s[0], q[1] - s[1]) for s in stations)
                            + rng.uniform(0, 4)))

    # --- campos de riesgo y viento
    hotspots = [(rng.uniform(10, 90), rng.uniform(10, 90), rng.uniform(8, 15), rng.uniform(2.0, 6.0))
                for _ in range(5)]
    wind = rng.uniform(0, math.pi)

    def risk_density(pt):
        v = sum(a * math.exp(-((pt[0] - hx) ** 2 + (pt[1] - hy) ** 2) / (2 * s * s))
                for hx, hy, s, a in hotspots)
        v += sum(1.2 * math.exp(-point_polygon_distance(pt, P) / 8.0) for P in polygons)
        return v

    nodes = [{"id": 0, "type": "hub", "x": round(hub[0], 3), "y": round(hub[1], 3)}]
    for i, p in enumerate(deliveries, 1):
        nodes.append({"id": i, "type": "delivery", "x": round(p[0], 3), "y": round(p[1], 3)})
    for j, p in enumerate(stations):
        nodes.append({"id": n_deliveries + 1 + j, "type": "station", "x": round(p[0], 3), "y": round(p[1], 3)})

    edges = []
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            pa = (nodes[a]["x"], nodes[a]["y"])
            pb = (nodes[b]["x"], nodes[b]["y"])
            d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            samples = [(pa[0] + (pb[0] - pa[0]) * t / 6, pa[1] + (pb[1] - pa[1]) * t / 6) for t in range(7)]
            rho = 0.1 + sum(risk_density(s) for s in samples) / len(samples)
            ang = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
            cons = d * (0.9 + 0.5 * abs(math.cos(ang - wind))) * rng.uniform(0.95, 1.05)
            edges.append({"u": a, "v": b, "w": [round(d, 4), round(d * rho, 4), round(cons, 4)]})

    return {
        "name": name or f"inst_n{n_deliveries}",
        "seed": seed,
        "area": [AREA, AREA],
        "battery_capacity": battery,
        "nodes": nodes,
        "no_fly_zones": [{"id": f"Z{i + 1}", "vertices": [[round(x, 3), round(y, 3)] for x, y in P]}
                         for i, P in enumerate(polygons)],
        "edges": edges,
    }


def _is_feasible(data: dict) -> bool:
    """Acepta la instancia si hay solución factible y la geometría deja ≥ 3 zonas no-fly."""
    if len(data["no_fly_zones"]) < 3:
        return False
    inst = instance_from_dict(data)
    if inst.n_blocked == 0:
        return False
    for lam in (0.0, 0.5, 1.0):
        if pareto_decode(inst, nn_permutation(inst, lam), cap_per_k=10):
            return True
    return False


def generate(n_deliveries, n_stations, n_polygons, seed, **kw) -> dict:
    s = seed
    while True:
        data = build_instance(n_deliveries, n_stations, n_polygons, s, **kw)
        if _is_feasible(data):
            return data
        s += 1000


SPECS = [  # (N, M estaciones, P zonas no-fly, semilla)
    (8, 4, 3, 11),
    (10, 5, 3, 21),
    (12, 5, 4, 31),
    (15, 5, 4, 41),
    (20, 6, 4, 51),
    (25, 6, 5, 61),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/instances")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for n, m, p, seed in SPECS:
        data = generate(n, m, p, seed)
        path = os.path.join(args.out, f"inst_n{n}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
        inst = instance_from_dict(data)
        print(inst.summary(), "->", path)


if __name__ == "__main__":
    main()
