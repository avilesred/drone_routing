# exact_bb — Branch & Bound multiobjetivo exacto

`branch_and_bound.py::solve(inst, time_limit=60)` devuelve el frente de Pareto en
(distancia, riesgo, recargas).

* **Ramificación**: DFS; cada nodo del árbol es una etiqueta `(d, r, k, b)` del estado
  (conjunto visitado, último nodo) y se expande a cada (destino, opción de tramo) factible.
* **Cota inferior vectorial**: suma de los mínimos tramos de entrada de los nodos pendientes
  (y del hub) para `d` y `r`; para recargas, `ceil((E_min − b) / Q)` con `E_min` la suma
  análoga del consumo. Se poda si un punto del archivo domina el vector cota.
* **Dominancia de etiquetas**: en un mismo estado, `(d, r, k)` no peores y batería no menor.
* **Cota superior inicial**: vecino más cercano + 2-opt/Or-opt con varias ponderaciones.
* `Result.optimal` es `True` solo si el árbol se agotó antes del límite de tiempo.
  Hay un tope de 1.5 M de etiquetas memorizadas (solo debilita la poda, no la exactitud).

Verificado en `tests/test_algorithms.py` contra enumeración completa en una instancia pequeña.
