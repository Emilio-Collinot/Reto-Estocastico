"""Modelo de elección de escenarios y algoritmo genético del Entregable 2."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

KEY = ['territorio', 'categoria', 'escenario', 'id_optimizacion']
GROUP = ['territorio', 'categoria']
OBJECTIVES = ['Revenue', 'Volume', 'ValueShare']


@dataclass
class Instancia:
    nombre: str
    productos: pd.DataFrame
    escenarios: pd.DataFrame
    grupos: list
    candidatos: list
    base: np.ndarray

    @property
    def n(self):
        return len(self.escenarios)

    @property
    def wpi(self):
        return self.escenarios['D'].to_numpy() / self.base[0]

    def indicadores(self, seleccion):
        """Selección: índice absoluto de un escenario por grupo."""
        R, Q, M, D = self.escenarios[['R', 'Q', 'M', 'D']].to_numpy()[seleccion].sum(axis=-2)
        return np.array([R, Q, R / M, D / self.base[0]])

    def preparar_filas(self, seleccion):
        elegido = self.escenarios.iloc[seleccion][KEY]
        return self.productos.merge(elegido, on=KEY, validate='many_to_one')


def construir_instancia(df, nombre, territorios=None):
    p = df.copy() if territorios is None else df[df.territorio.isin(territorios)].copy()
    p['R'] = p.precio_simulado * p.volumen_opt
    p['RB'] = p.precio_base * p.volumen_base
    p['D'] = (p.precio_simulado - p.precio_base) * p.volumen_base
    tab = p.groupby(KEY, sort=True).agg(R=('R', 'sum'), Q=('volumen_opt', 'sum'),
        D=('D', 'sum'), RB=('RB', 'sum'), QB=('volumen_base', 'sum'),
        VS=('value_share_opt', 'first'), VSB=('value_share_base', 'first')).reset_index()
    if (tab[['VS', 'VSB']] <= 0).any().any():
        raise ValueError('Value Share debe ser positivo para estimar el tamaño de mercado')
    tab['M'] = tab.R / tab.VS
    tab['MB'] = tab.RB / tab.VSB
    grupos, candidatos = [], []
    for nombre_grupo, datos in tab.groupby(GROUP, sort=True):
        grupos.append(nombre_grupo)
        candidatos.append(datos.index.to_numpy())
    base = tab.groupby(GROUP).first()[['RB', 'QB', 'MB']].sum().to_numpy()
    return Instancia(nombre, p, tab, grupos, candidatos, base)


def exacto(inst, objetivo, tope, limite=60):
    """MILP (HiGHS); para el cociente Value Share, Dinkelbach + MILP."""
    inicio = perf_counter()
    t = inst.escenarios
    R, Q, M = (t[k].to_numpy() for k in ('R', 'Q', 'M'))
    n, G = inst.n, len(inst.grupos)
    filas = np.repeat(np.arange(G), [len(c) for c in inst.candidatos])
    A = csr_matrix((np.ones(n), (filas, np.concatenate(inst.candidatos))), shape=(G, n))
    rest = [LinearConstraint(A, np.ones(G), np.ones(G)), LinearConstraint(inst.wpi, -np.inf, tope)]
    escala = {'Revenue': inst.base[0], 'Volume': inst.base[1], 'ValueShare': inst.base[2]}[objetivo]
    ratio = inst.base[0] / inst.base[2]
    seleccionado, resultado, cota, certificado = None, None, np.nan, False
    iteraciones = 0
    while perf_counter() - inicio < limite:
        iteraciones += 1
        coef = {'Revenue': R, 'Volume': Q, 'ValueShare': R - ratio * M}[objetivo] / escala
        resultado = milp(-coef, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=rest,
            options={'time_limit': max(0.01, limite - (perf_counter() - inicio)), 'mip_rel_gap': 1e-9})
        if resultado.x is None:
            break
        seleccionado = np.array([c[np.argmax(resultado.x[c])] for c in inst.candidatos])
        valor = inst.indicadores(seleccionado)[OBJECTIVES.index(objetivo)]
        bound = getattr(resultado, 'mip_dual_bound', None)
        if objetivo != 'ValueShare':
            cota = -bound * escala if bound is not None else np.nan
            certificado = resultado.status == 0
            break
        # La cota del subproblema R-ratio*M permite acotar el cociente.
        mercado_min = sum(M[c].min() for c in inst.candidatos)
        if bound is not None:
            cota = ratio + max(0, -bound * escala) / mercado_min
        if resultado.status != 0:
            break
        if abs(valor - ratio) < 1e-10:
            certificado = True
            break
        ratio = valor
    tiempo = perf_counter() - inicio
    estado = 'optimo' if certificado else ('infactible' if resultado is not None and resultado.status == 2 else 'limite')
    if seleccionado is None:
        return dict(seleccion=None, estado=estado, tiempo=tiempo, cota=np.nan, gap=np.nan, iteraciones=iteraciones)
    valor = inst.indicadores(seleccionado)[OBJECTIVES.index(objetivo)]
    cota = max(cota, valor) if np.isfinite(cota) else np.nan
    gap = 100 * (cota - valor) / abs(valor) if np.isfinite(cota) and valor else np.nan
    return dict(seleccion=seleccionado, estado=estado, tiempo=tiempo, cota=cota, gap=gap, iteraciones=iteraciones)


def greedy(inst, objetivo, tope):
    """Heurística incremental: iniciar en menor costo y mejorar beneficio/costo."""
    datos = inst.escenarios[['R', 'Q', 'M']].to_numpy()
    w = inst.wpi
    solucion = np.array([c[np.argmin(w[c])] for c in inst.candidatos])
    total = datos[solucion].sum(axis=0)
    usado = w[solucion].sum()
    idx = OBJECTIVES.index(objetivo)
    def valor(a):
        return a[..., 0] / a[..., 2] if idx == 2 else a[..., idx]
    while True:
        actual = valor(total)
        mejor = 0
        movimiento = None
        for i, c in enumerate(inst.candidatos):
            d = w[c] - w[solucion[i]]
            ganancia = valor(total - datos[solucion[i]] + datos[c]) - actual
            razon = np.where((ganancia > max(abs(actual) * 1e-12, 1e-12)) & (usado + d <= tope + 1e-12), ganancia / np.maximum(d, 1e-12), -np.inf)
            j = np.argmax(razon)
            if razon[j] > mejor:
                mejor, movimiento = razon[j], (i, c[j])
        if movimiento is None:
            return solucion
        i, nuevo = movimiento
        total += datos[nuevo] - datos[solucion[i]]
        usado += w[nuevo] - w[solucion[i]]
        solucion[i] = nuevo


def genetico(inst, objetivo, tope, semilla, poblacion=200, generaciones=500,
             paciencia=100, cruza=0.9, elite=5, torneo=3):
    inicio = perf_counter()
    rng = np.random.default_rng(semilla)
    G = len(inst.grupos)
    base = np.array([inst.base[0], inst.base[1], inst.base[0] / inst.base[2]])
    datos = inst.escenarios[['R', 'Q', 'M']].to_numpy()
    w = inst.wpi
    idx = OBJECTIVES.index(objetivo)

    def evaluar(p):
        tot = datos[p].sum(axis=1)
        obj = tot[:, 0] / tot[:, 2] if idx == 2 else tot[:, idx]
        wpi = w[p].sum(axis=1)
        fitness = obj / base[idx] - 1000 * np.maximum(0, wpi - tope)
        return fitness, obj, wpi

    pop = np.column_stack([rng.choice(c, size=poblacion) for c in inst.candidatos])
    pop[0] = greedy(inst, objetivo, tope)
    historial, mejor, mejor_valor, mejor_fitness, sin_mejora = [], None, -np.inf, -np.inf, 0
    for gen in range(generaciones + 1):
        fit, obj, wpi = evaluar(pop)
        factibles = np.flatnonzero(wpi <= tope + 1e-12)
        if len(factibles):
            i = factibles[np.argmax(obj[factibles])]
            if obj[i] > mejor_valor:
                mejor, mejor_valor = pop[i].copy(), obj[i]
        historial.append(mejor_valor if mejor is not None else np.nan)
        if fit.max() > mejor_fitness + 1e-12:
            mejor_fitness, sin_mejora = fit.max(), 0
        else:
            sin_mejora += 1
        if gen == generaciones or sin_mejora >= paciencia:
            break
        orden = np.argsort(-fit)[:elite]
        parejas = (poblacion - elite + 1) // 2
        grupos_torneo = rng.integers(poblacion, size=(parejas, 2, torneo))
        ganadores = np.take_along_axis(grupos_torneo, np.argmax(fit[grupos_torneo], axis=-1)[..., None], axis=-1).squeeze(-1)
        padres = pop[ganadores]
        mascara = (rng.random((parejas, G)) < 0.5) & (rng.random((parejas, 1)) < cruza)
        hijos = np.vstack([np.where(mascara, padres[:, 1], padres[:, 0]), np.where(mascara, padres[:, 0], padres[:, 1])])
        for j, c in enumerate(inst.candidatos):
            mutar = rng.random(len(hijos)) < 1 / G
            hijos[mutar, j] = rng.choice(c, size=mutar.sum())
        pop = np.vstack([pop[orden], hijos])[:poblacion]
    return dict(seleccion=mejor, estado='factible' if mejor is not None else 'sin_solucion', tiempo=perf_counter()-inicio,
        historial=historial, generaciones=gen)
