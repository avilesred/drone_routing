"""Instancia del problema: lectura de .json, filtrado geométrico y tabla de tramos.

Convención de índices locales (tras cargar):
    0           -> hub central
    1..N        -> puntos de entrega (destinos)
    N+1..N+M    -> estaciones de recarga

Un *tramo* (leg) es lo que se recorre entre dos nodos consecutivos de la ruta
(hub/destino -> destino/hub). Puede ser directo o hacer una parada de recarga
en una única estación s (u -> s -> v). Cada opción es la tupla

    (d, r, pre, post, k, s)

con d, r = distancia y riesgo acumulados, pre = batería consumida antes de la
recarga (o todo el consumo si es directo), post = consumo tras recargar,
k = 1 si hay recarga (0 si no) y s = estación (-1 si es directo).
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

from .geometry import segment_hits_polygon

INF = float("inf")
EPS = 1e-9

Option = Tuple[float, float, float, float, int, int]


class Instance:
    def __init__(self, name, Q, coords, orig_ids, n_deliveries, n_stations,
                 polygons, D, R, E):
        self.name = name
        self.Q = float(Q)
        self.coords = coords
        self.orig_ids = orig_ids
        self.N = n_deliveries
        self.M = n_stations
        self.n = len(coords)
        self.polygons = polygons
        self.D, self.R, self.E = D, R, E          # pesos crudos (matrices n x n)
        self.hub = 0
        self.deliveries = list(range(1, self.N + 1))
        self.stations = list(range(self.N + 1, self.N + 1 + self.M))
        self._build_graph()
        self._build_legs()
        self._scales = None

    # ------------------------------------------------------------------ grafo
    def _build_graph(self) -> None:
        """Marca aristas bloqueadas por zonas no-fly (tests de intersección)."""
        n, Q = self.n, self.Q
        self.blocked = [[False] * n for _ in range(n)]
        self.usable = [[False] * n for _ in range(n)]
        total = nblocked = nover = 0
        for u in range(n):
            for v in range(u + 1, n):
                if self.D[u][v] == INF:
                    continue
                total += 1
                if any(segment_hits_polygon(self.coords[u], self.coords[v], P)
                       for P in self.polygons):
                    self.blocked[u][v] = self.blocked[v][u] = True
                    nblocked += 1
                    continue
                if self.E[u][v] > Q + EPS:        # no alcanzable ni con batería llena
                    nover += 1
                    continue
                self.usable[u][v] = self.usable[v][u] = True
        self.n_edges, self.n_blocked, self.n_over_battery = total, nblocked, nover

    # ------------------------------------------------------------------ tramos
    def _build_legs(self) -> None:
        N = self.N
        self.legs: List[List[List[Option]]] = [[[] for _ in range(N + 1)] for _ in range(N + 1)]
        self.leg_map: List[List[Dict[int, Option]]] = [[{} for _ in range(N + 1)] for _ in range(N + 1)]
        self.min_pre = [[INF] * (N + 1) for _ in range(N + 1)]
        for u in range(N + 1):
            for v in range(N + 1):
                if u == v:
                    continue
                opts: List[Option] = []
                if self.usable[u][v]:
                    opts.append((self.D[u][v], self.R[u][v], self.E[u][v], 0.0, 0, -1))
                vias = []
                for s in self.stations:
                    if self.usable[u][s] and self.usable[s][v]:
                        vias.append((self.D[u][s] + self.D[s][v], self.R[u][s] + self.R[s][v],
                                     self.E[u][s], self.E[s][v], 1, s))
                for a in vias:                      # descarta vías dominadas por otra vía
                    dominated = False
                    for b in vias:
                        if b is a:
                            continue
                        if (b[0] <= a[0] + EPS and b[1] <= a[1] + EPS and b[2] <= a[2] + EPS
                                and b[3] <= a[3] + EPS
                                and (b[0] < a[0] - EPS or b[1] < a[1] - EPS
                                     or b[2] < a[2] - EPS or b[3] < a[3] - EPS)):
                            dominated = True
                            break
                    if not dominated:
                        opts.append(a)
                self.legs[u][v] = opts
                self.leg_map[u][v] = {o[5]: o for o in opts}
                if opts:
                    self.min_pre[u][v] = min(o[2] for o in opts)

    def scales(self) -> Tuple[float, float]:
        """Escalas (distancia media y riesgo medio del mejor tramo) para normalizar."""
        if self._scales is None:
            ds, rs, c = 0.0, 0.0, 0
            for u in range(self.N + 1):
                for v in range(u + 1, self.N + 1):
                    if self.legs[u][v]:
                        ds += min(o[0] for o in self.legs[u][v])
                        rs += min(o[1] for o in self.legs[u][v])
                        c += 1
            self._scales = (ds / max(c, 1), rs / max(c, 1))
        return self._scales

    def step(self, b: float, opt: Option):
        """Batería tras recorrer opt partiendo con carga b (None si no alcanza)."""
        if b < opt[2] - EPS:
            return None
        return b - opt[2] if opt[5] < 0 else self.Q - opt[3]

    def summary(self) -> str:
        return (f"{self.name}: N={self.N} destinos, M={self.M} estaciones, "
                f"{len(self.polygons)} zonas no-fly, Q={self.Q:g}, aristas={self.n_edges} "
                f"(bloqueadas por no-fly: {self.n_blocked})")


def instance_from_dict(data: dict) -> Instance:
    nodes = data["nodes"]
    hubs = [x for x in nodes if x["type"] == "hub"]
    if len(hubs) != 1:
        raise ValueError("la instancia debe tener exactamente un nodo 'hub'")
    dels = [x for x in nodes if x["type"] == "delivery"]
    sts = [x for x in nodes if x["type"] == "station"]
    ordered = hubs + dels + sts
    orig_ids = [x["id"] for x in ordered]
    id2loc = {oid: i for i, oid in enumerate(orig_ids)}
    coords = [(float(x["x"]), float(x["y"])) for x in ordered]
    n = len(coords)
    D = [[INF] * n for _ in range(n)]
    R = [[INF] * n for _ in range(n)]
    E = [[INF] * n for _ in range(n)]
    for e in data["edges"]:
        u, v = id2loc[e["u"]], id2loc[e["v"]]
        d, r, en = e["w"]
        D[u][v] = D[v][u] = float(d)
        R[u][v] = R[v][u] = float(r)
        E[u][v] = E[v][u] = float(en)
    polygons = [[(float(px), float(py)) for px, py in z["vertices"]]
                for z in data["no_fly_zones"]]
    return Instance(data.get("name", "instance"), data["battery_capacity"], coords, orig_ids,
                    len(dels), len(sts), polygons, D, R, E)


def load_instance(path: str) -> Instance:
    with open(path, "r", encoding="utf-8") as fh:
        return instance_from_dict(json.load(fh))
