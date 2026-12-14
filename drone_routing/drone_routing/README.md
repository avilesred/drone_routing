# Planificación de rutas de dron multiobjetivo con recargas y zonas no-fly

Circuito hamiltoniano sobre un mapa con **destinos**, **estaciones de recarga** y
**zonas no-fly** (polígonos). Se parte y se vuelve al **hub central**, se visita cada destino
una sola vez y se minimizan simultáneamente

1. la **distancia** total,
2. el **riesgo** acumulado y
3. el **número de paradas de recarga**,

sin que ninguna arista intersecte una zona no-fly (tests de intersección de segmentos del
tema 7) y respetando la capacidad de batería. Cada arista tiene el peso vectorial
`w = <distancia, riesgo, consumo de batería>`.

Tres enfoques, uno por carpeta:

| Carpeta | Algoritmo | Garantía |
|---|---|---|
| `exact_bb/` | Branch & Bound multiobjetivo (cota inferior vectorial + dominancia de etiquetas) | Frente de Pareto exacto si termina en el límite de tiempo; si no, frente parcial (anytime) |
| `geo_heuristic/` | Envolvente convexa + inserción más barata + 2-opt guiado por cruces + Or-opt, sobre una rejilla de pesos | Heurística, milisegundos |
| `metaheuristic/` | NSGA-II con cromosoma (permutación + genes de recarga) y reparación | Aproximación del frente |

`common/` contiene lo compartido: geometría (`geometry.py`), carga de instancias y tabla de
tramos (`instance.py`), decodificador Pareto por programación dinámica (`decode.py`),
búsqueda local, métricas (`pareto.py`: dominancia, hipervolumen 3D exacto, diversidad) y
validación independiente de soluciones (`solution.py`).

## Requisitos e instalación

Python ≥ 3.9 con `numpy` y `matplotlib` (para compilar la memoria: `pdflatex`).

```bash
make install            # pip install -r requirements.txt
# o con Poetry:  poetry install && poetry run python main.py --instance ...
```

## Ejecución con un solo comando

```bash
make run                                              # los 3 algoritmos sobre data/instances/inst_n10.json
make run INSTANCE=data/instances/inst_n15.json        # otra instancia .json
make run INSTANCE=mi_instancia.json ALGO=meta TL=60   # un algoritmo concreto (exact | geo | meta | all)
```

Equivalente directo: `python main.py --instance <archivo.json> [--algo all|exact|geo|meta] [--time-limit 30] [--seed 0] [--plot]`.
Imprime una tabla resumen y escribe en `results/run/` el frente de cada algoritmo (CSV y JSON,
con la ruta nodo a nodo) y, con `--plot`, los mapas de la ruta de menor distancia y de menor riesgo.
Todas las soluciones se **validan** de forma independiente antes de mostrarse (circuito
hamiltoniano, ninguna arista toca una zona no-fly, batería no negativa, objetivos recalculados).

## Formato de instancia (`.json`)

```json
{
  "name": "inst_n10",
  "battery_capacity": 160.0,
  "nodes": [{"id": 0, "type": "hub", "x": 50, "y": 50},
            {"id": 1, "type": "delivery", "x": 12.3, "y": 80.1},
            {"id": 11, "type": "station", "x": 70.0, "y": 20.5}],
  "no_fly_zones": [{"id": "Z1", "vertices": [[30, 30], [40, 30], [38, 42]]}],
  "edges": [{"u": 0, "v": 1, "w": [distancia, riesgo, consumo]}]
}
```

Exactamente un nodo `hub`; los tipos son `hub`, `delivery` y `station`. Las aristas se dan
sin dirección; las que cruzan una zona no-fly se descartan al cargar con los tests de
intersección, no hace falta marcarlas.
Modelo de recarga: entre dos nodos consecutivos de la ruta el dron puede hacer una parada en
**una** estación (recarga completa a `battery_capacity`); el hub carga al inicio.

## Reproducir los experimentos

```bash
make instances      # regenera data/instances/inst_n{8,10,12,15,20,25}.json (semillas fijas)
make experiments    # 5 réplicas por algoritmo e instancia + memoria pico  -> results/raw_results.json
python scripts/analyze.py   # summary.csv, results/figures/*.png, tablas LaTeX en report/
make report         # compila report/memoria.tex -> report/memoria.pdf
make test           # tests unitarios (geometría y B&B contra fuerza bruta)
```

Las instancias obligatorias son `inst_n10`, `inst_n15`, `inst_n20` e `inst_n25` (≥ 3 zonas no-fly
cada una); `inst_n8` e `inst_n12` son auxiliares que permiten ver el crecimiento del B&B antes
de que agote el tiempo.

## Estructura

```
exact_bb/        branch_and_bound.py
geo_heuristic/   geo_heuristic.py
metaheuristic/   nsga2.py
common/          geometry, instance, decode, localsearch, pareto, solution, plotting
scripts/         generate_instances.py, run_experiments.py, analyze.py
tests/           test_geometry.py, test_algorithms.py
data/instances/  instancias .json
results/         raw_results.json, summary.csv, figures/, fronts/
report/          memoria.tex, memoria.pdf, tablas generadas
main.py  Makefile  pyproject.toml  requirements.txt
```

Enlace del repositorio: https://github.com/avilesred/drone_routing
