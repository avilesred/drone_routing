# geo_heuristic — heurística geométrica

`geo_heuristic.py::solve(inst)`:

1. Envolvente convexa (Andrew, `common/geometry.py::convex_hull`) de hub + destinos.
2. Inserción más barata de los puntos interiores con el coste escalar
   `λ·d/ds + (1−λ)·r/rs + μ·recargas` del mejor tramo (directo o vía estación).
3. 2-opt **guiado por cruces**: se examinan antes los pares de aristas que se cortan
   (`proper_intersection`, test de orientación del tema 7); después 2-opt completo y Or-opt.
4. Decodificación Pareto de recargas para el orden y su inverso
   (`common/decode.py::pareto_decode`).

Se repite para una rejilla de 11 valores de λ × 3 valores de μ y se filtra por dominancia.
