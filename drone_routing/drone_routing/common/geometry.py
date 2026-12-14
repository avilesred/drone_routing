"""Geometría computacional (tema 7).

Contiene los tests de orientación e intersección de segmentos basados en el
producto vectorial, el test punto-en-polígono, la envolvente convexa
(Andrew / monotone chain) y distancias punto-segmento.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]
EPS = 1e-9


def cross(o: Point, a: Point, b: Point) -> float:
    """Producto vectorial (a-o) x (b-o). Positivo si o->a->b gira a la izquierda."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def orientation(p: Point, q: Point, r: Point) -> int:
    """+1 antihorario (CCW), -1 horario, 0 colineales."""
    v = cross(p, q, r)
    if v > EPS:
        return 1
    if v < -EPS:
        return -1
    return 0


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """Dados p, q, r colineales: ¿q está en el segmento pr?"""
    return (min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS
            and min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS)


def segments_intersect(p1: Point, q1: Point, p2: Point, q2: Point) -> bool:
    """Test clásico de intersección de segmentos cerrados (caso general + colineales)."""
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, q2, q1):
        return True
    if o3 == 0 and on_segment(p2, p1, q2):
        return True
    if o4 == 0 and on_segment(p2, q1, q2):
        return True
    return False


def proper_intersection(p1: Point, q1: Point, p2: Point, q2: Point) -> bool:
    """Cruce propio: los segmentos se cortan en un punto interior de ambos."""
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)
    return o1 * o2 < 0 and o3 * o4 < 0


def point_in_polygon(pt: Point, poly: Sequence[Point]) -> bool:
    """Ray casting; los puntos del borde cuentan como interiores."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if orientation(a, b, pt) == 0 and on_segment(a, pt, b):
            return True
        if (a[1] > y) != (b[1] > y):
            x_cross = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < x_cross:
                inside = not inside
    return inside


def segment_hits_polygon(a: Point, b: Point, poly: Sequence[Point]) -> bool:
    """¿El segmento ab toca/atraviesa la zona no-fly (borde incluido)?

    Se comprueba la intersección con cada arista del polígono y, para cubrir
    segmentos totalmente contenidos, si el punto medio queda dentro.
    """
    n = len(poly)
    for i in range(n):
        if segments_intersect(a, b, poly[i], poly[(i + 1) % n]):
            return True
    mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    return point_in_polygon(mid, poly)


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    if L2 < EPS:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def point_polygon_distance(p: Point, poly: Sequence[Point]) -> float:
    if point_in_polygon(p, poly):
        return 0.0
    n = len(poly)
    return min(point_segment_distance(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def convex_hull(points: Sequence[Point]) -> List[int]:
    """Envolvente convexa (Andrew). Devuelve índices en orden antihorario, sin colineales."""
    idx = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
    if len(idx) <= 2:
        return idx
    lower: List[int] = []
    for i in idx:
        while len(lower) >= 2 and cross(points[lower[-2]], points[lower[-1]], points[i]) <= 0:
            lower.pop()
        lower.append(i)
    upper: List[int] = []
    for i in reversed(idx):
        while len(upper) >= 2 and cross(points[upper[-2]], points[upper[-1]], points[i]) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]
