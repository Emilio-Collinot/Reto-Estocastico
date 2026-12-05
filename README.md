# Reto Estocástico — Entregable 3

Experimentación y validación de la selección de escenarios de precios para Arca Continental. Se utilizan los datos proporcionados por el socio formador, con un escenario elegido por grupo territorio–categoría y un máximo global de WPI.

## Archivos

- `modelo.py`: preparación, modelo matemático exacto (MILP y Dinkelbach) y algoritmo genético con inicialización greedy.
- `experimentos.py`: tres instancias, 30 semillas independientes por instancia y objetivo, Monte Carlo, sensibilidad, tablas reproducibles y gráficas.
- `app.py`: interfaz local para consultar portafolios, seleccionar objetivo y evaluar incertidumbre.
- `requirements.txt`: dependencias.

## Reproducir los experimentos

```bash
python -m pip install -r requirements.txt
python experimentos.py "Resultados de Optimizacion(1).csv" --transferencias "Resumen de Escenarios(1).csv" --salida resultados
```

Los CSV de entrada y los resultados derivados se mantienen localmente debido a la confidencialidad de los datos. Los archivos se guardan en `resultados/`. El archivo de resultados de optimización debe contener las columnas `id_producto`, `categoria`, `escenario`, `territorio`, `id_optimizacion`, `precio_base`, `precio_simulado`, `volumen_base`, `volumen_opt`, `value_share_base`, `value_share_opt`.

Para abrir la aplicación local:

```bash
streamlit run app.py
```

## Protocolo

I1 usa el primer territorio, I2 los primeros tres e I3 todos los territorios (orden lexicográfico); se conservan los escenarios y productos originales de cada grupo. Se utiliza el WPI máximo de 5% en la comparación principal. El solver dispone de 60 s por ejecución. Revenue y Volume se resuelven con HiGHS mediante SciPy; Value Share se resuelve mediante programación fraccional discreta de Dinkelbach, una extensión del modelo anterior.

AG: población 200, torneo 3, cruza uniforme 0.9, mutación por gen 1/|G|, élite 5, penalización 1000, 500 generaciones o 100 sin mejora, semillas 42 a 71. Reporta la mejor solución factible encontrada durante la ejecución. Cada objetivo se maximiza por separado.

Monte Carlo: 1,000 corridas por portafolio, números aleatorios comunes, semilla 42, parámetros del Entregable 2. El WPI se calcula con volumen base fijo, de modo que su cumplimiento no depende de la incertidumbre del volumen posterior a la decisión. Los intervalos de confianza corresponden a la media; P5–P95 describe dispersión de resultados.

El número de productos no optimizados externos al CSV es desconocido y sus contribuciones no se incluyen en los indicadores. El conteo de SKU sin cambio en el CSV no sustituye ese dato. Se informa como limitación del análisis.

La sensibilidad considera WPI desde 0% hasta un límite alto, y un límite negativo hipotético para demostrar infactibilidad. Las combinaciones factibles se estiman con un millón de portafolios uniformes: una estimación cero no prueba infactibilidad. Se usa el mínimo alcanzable y el solver para certificarla.

## Fundamentos

Implementación propia basada en la formulación y el protocolo del Reto Entregable 2 (29/11/2026). El repositorio de aquel entregable es [gemaruiz27/reto_opti_estocastica](https://github.com/gemaruiz27/reto_opti_estocastica). No se incorpora código de aquel repositorio; se conservan la formulación y los parámetros acordados en el documento académico.

- Sinha, P. y Zoltners, A. A. (1979). The Multiple-Choice Knapsack Problem. *Operations Research*, 27(3), 503–515.
- Dinkelbach, W. (1967). On Nonlinear Fractional Programming. *Management Science*, 13(7), 492–498.
