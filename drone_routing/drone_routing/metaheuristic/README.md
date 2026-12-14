# metaheuristic — NSGA-II

`nsga2.py::solve(inst, seed=0, pop_size=200, generations=300+20N)`.

* Cromosoma: permutación de destinos + un gen por destino con la estación de recarga del
  tramo que llega a él (`-1` = directo).
* Decodificación con reparación lamarckiana (si el gen no existe por una arista no-fly o la
  batería no alcanza, se sustituye por la mejor opción factible que permita continuar).
* Individuos infactibles tratados con la dominancia con restricciones de Deb.
* Operadores: torneo binario (rango + crowding), cruce OX + uniforme de genes,
  mutación swap / inversión / inserción + mutación de genes de recarga.
* Archivo externo de soluciones no dominadas; es lo que se devuelve como frente.
