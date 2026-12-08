# Predicción de Abandono de Clientes — Telco Customer Churn

**MLY1101 Machine Learning · Caso A · Evaluación Final Transversal**
Instituto Profesional Duoc UC · Escuela de Informática y Telecomunicaciones · Sede Plaza Norte

**Integrantes:** Abraham Alejandro Abanto Sánchez · Bastián Isaías Soto González · Andrés Vicente Silva Díaz
**Docente:** Víctor Andrés Trigo Rojas

Informe técnico del proyecto. Documenta el desarrollo completo, desde el problema de negocio hasta la optimización, los ensambles y la selección del modelo final, y cómo reproducirlo. Cada resultado citado aquí sale de los notebooks de `notebooks/`.

## Resumen ejecutivo

- **Problema:** el 26,5% de los clientes abandona (1.869 de 7.043). Sus cargos mensuales sumaban USD 139.131, el 30,5% de la facturación mensual.
- **Solución:** un modelo de **votación suave** (Regresión Logística + Random Forest + HistGradientBoosting) que ordena a los clientes por riesgo, y una segmentación K-Means que orienta la oferta.
- **Resultado en test:** detecta el **82,1%** de los abandonos (meta ≥ 80%), con 51,6% de precisión, e identifica el 84,0% del ingreso mensual en riesgo contactando al 42,2% de los clientes.
- **Recomendación:** validar con un piloto A/B y priorizar a los clientes nuevos de fibra sin contrato.
- **Cautela:** los datos son ficticios y la mejora del ensamble es pequeña. El intervalo de confianza del recall (77,9% a 85,8%) no asegura que siempre se supere el 80%.

---

## Índice

- [Resumen ejecutivo](#resumen-ejecutivo)

1. [Descripción del problema de negocio](#1-descripción-del-problema-de-negocio)
2. [Objetivos del proyecto](#2-objetivos-del-proyecto)
3. [Definición de KPIs](#3-definición-de-kpis-que-resolverán-el-problema-de-negocio)
4. [Descripción de las fuentes de datos](#4-descripción-de-las-fuentes-de-datos-utilizadas)
5. [Preparación y análisis exploratorio de los datos (EDA)](#5-preparación-y-análisis-exploratorio-de-los-datos-eda)
6. [Metodología utilizada (CRISP-DM)](#6-metodología-utilizada-crisp-dm)
7. [Desarrollo de los modelos de aprendizaje automático](#7-desarrollo-de-los-modelos-de-aprendizaje-automático)
8. [Optimización de hiperparámetros y técnicas de ensamble](#8-optimización-de-hiperparámetros-y-técnicas-de-ensamble)
9. [Evaluación de resultados y selección del modelo final](#9-evaluación-de-resultados-y-selección-del-modelo-final)
10. [Evaluación de sesgos, ética y privacidad](#10-evaluación-de-sesgos-ética-y-privacidad)
11. [Conclusiones, limitaciones y recomendaciones](#11-conclusiones-limitaciones-y-recomendaciones)
12. [Estructura del proyecto](#12-estructura-del-proyecto)
13. [Cómo reproducir el proyecto](#13-cómo-reproducir-el-proyecto)
14. [Referencias](#14-referencias)

---

## 1. Descripción del problema de negocio

Una empresa de telecomunicaciones que ofrece telefonía fija e Internet pierde clientes que dan de baja el servicio (**churn**). Cada baja significa perder un ingreso recurrente mensual y también la inversión que costó captar a ese cliente.

**Contexto de la industria.** El mercado de telecomunicaciones es muy competitivo, los servicios son cada vez más parecidos entre empresas y cambiarse de compañía es fácil y barato para el cliente. Por eso la fidelización no depende solo del precio. También depende de la calidad del servicio, de la atención y de la capacidad de la empresa de **anticiparse** antes de que el cliente decida irse.

**Consecuencias del abandono:**
- Pérdida directa del ingreso mensual de los servicios contratados.
- Pérdida del costo de adquisición (CAC) invertido en el cliente, que no alcanza a recuperarse si el cliente se va antes de lo esperado.
- Efecto reputacional: un cliente insatisfecho comparte su mala experiencia.
- Presión sobre el área comercial, que debe invertir más en captar clientes nuevos solo para mantener la base.

**Problema a resolver:** identificar, con los datos demográficos, de servicios y de facturación de cada cliente, **qué clientes tienen mayor probabilidad de abandonar**, para que el área comercial pase de una retención **reactiva** (actuar cuando el cliente ya pidió la baja) a una **proactiva** (contactarlo antes con una oferta adecuada a su perfil).

**Alcance acumulado:**
- **EP1:** comprensión del negocio, EDA y preparación de los datos.
- **EP2:** dos modelos supervisados (Regresión Logística y Random Forest), segmentación K-Means y evaluación con KPIs de negocio.
- **EP3:** optimización de hiperparámetros, técnicas de ensamble, evaluación de la capacidad de generalización y selección justificada de la solución óptima, comparada con el modelo de la EP2.
- **EFT (esta entrega):** integración y síntesis del proyecto completo.

## 2. Objetivos del proyecto

**Objetivo general:** construir una solución de Machine Learning que estime la probabilidad de abandono de cada cliente y permita priorizar y personalizar campañas de retención.

**Objetivos específicos:**
1. Comprender el negocio y los factores asociados al abandono de clientes.
2. Evaluar el origen y la calidad de los datos y explorarlos (EDA) con métricas y pruebas estadísticas.
3. Preparar y transformar los datos para el modelamiento sin filtrar información del conjunto de prueba.
4. Implementar y comparar dos modelos supervisados de clasificación (Regresión Logística y Random Forest), justificando el algoritmo y su configuración.
5. Aplicar una técnica no supervisada (K-Means) para descubrir segmentos de clientes útiles para diseñar campañas.
6. Evaluar los modelos con métricas adecuadas a datos desbalanceados y traducirlas en KPIs y recomendaciones de negocio.
7. Evaluar los sesgos, la ética y la privacidad del uso de los datos y del modelo.
8. **(EP3)** Optimizar los hiperparámetros de cada modelo y demostrar cuánto mejoran frente a su configuración por defecto.
9. **(EP3)** Implementar técnicas de ensamble (*bagging*, *boosting*, votación y *stacking*) y medir su aporte con pruebas estadísticas.
10. **(EP3)** Evaluar la capacidad de generalización y seleccionar, con un criterio explícito, la solución que mejor cumple los objetivos del negocio.

## 3. Definición de KPIs que resolverán el problema de negocio

| KPI | Definición | Modelo EP2 (test) | **Modelo final EP3 (test)** |
|---|---|---|---|
| **Tasa de churn (%)** | Clientes que abandonan / total de clientes. Mide el tamaño del problema. | 26,5% (1.869 de 7.043) | 26,5% |
| **Recall (sensibilidad)** | De los clientes que efectivamente se van, % que el modelo detecta a tiempo. **KPI más crítico**: un abandono no detectado es un cliente perdido sin oportunidad de retención. Meta: ≥ 80%. | 78,9% (295 de 374) ✗ | **82,1% (307 de 374) ✓** |
| **Precisión** | De los clientes marcados como riesgo, % que efectivamente se va. Controla el gasto en contactar a clientes que no se iban a ir. | 50,3% | **51,6%** |
| **Costo evitado (ingreso protegible)** | Ingreso mensual de los clientes que se van y que el modelo identifica, sobre el ingreso mensual total en riesgo. | 82,8% (USD 22.542 de 27.215), contactando al 41,7% | **84,0% (USD 22.859 de 27.215)**, contactando al 42,2% |
| **Beneficio neto anual** (EP3) | Ingreso retenido en 12 meses − costo de contactar, con supuestos explícitos (USD 10 por contacto, 20% de éxito; ver §9.4). | USD 48.231 | **USD 48.913** |

Métricas técnicas de apoyo:
- **PR-AUC:** la métrica principal para comparar y optimizar modelos. Mide qué tan bien el modelo ordena a los clientes por riesgo, con foco en la clase minoritaria y sin depender del umbral.
- **ROC-AUC y F1:** se reportan como complemento.

## 4. Descripción de las fuentes de datos utilizadas

### 4.1 Origen

| Pregunta | Respuesta |
|---|---|
| ¿Quién publica los datos? | **IBM**, como *dataset* de muestra del producto **IBM Cognos Analytics** (versión 11.1.3+), publicado por el equipo *Samples Team* de IBM el 11-07-2019. |
| ¿Qué empresa? | Una **compañía de telecomunicaciones ficticia**: son datos de muestra creados para demostración; IBM no nombra una empresa real. |
| ¿Qué país? | **Estados Unidos, estado de California.** |
| ¿Qué período? | Un trimestre fiscal (**Q3**). IBM **no informa el año**. |
| ¿Qué contiene? | 7.043 clientes con servicios de telefonía fija e Internet. |
| ¿De dónde se obtuvo? | Kaggle, *Telco Customer Churn* (usuario *blastchar*), versión de 21 columnas. Archivo del proyecto: `data/Telco_Customer_Churn_Dataset.csv` (mismo contenido que el usado en la EP1). |

Cita de IBM: *"a fictional telco company that provided home phone and Internet services to 7043 customers in California in Q3"*.

### 4.2 Diccionario de variables (7.043 filas × 21 columnas)

| Grupo | Variables |
|---|---|
| Identificador | `customerID` (código anónimo; no se usa para modelar) |
| Demográficas | `gender` (Female/Male), `SeniorCitizen` (0/1, 65 años o más), `Partner` (tiene pareja), `Dependents` (tiene dependientes) |
| Servicios | `PhoneService`, `MultipleLines`, `InternetService` (DSL / Fiber optic / No), `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Cuenta y facturación | `tenure` (meses como cliente, 0–72), `Contract` (Month-to-month / One year / Two year), `PaperlessBilling`, `PaymentMethod` (4 métodos), `MonthlyCharges` (cargo mensual, USD), `TotalCharges` (cargo total acumulado, USD) |
| Objetivo | `Churn` (Yes/No): si el cliente abandonó |

### 4.3 Antecedentes: quién ha modelado estos datos y qué concluyó

| Estudio | Modelos | Resultado reportado | Conclusión |
|---|---|---|---|
| Zhu (2023), ICFIED 2023, Atlantis Press | LightGBM, Regresión Logística, Random Forest | Reg. Logística: recall 0,84, F1 0,65, AUC 78%. Random Forest: accuracy 0,79 pero recall 0,46 | La Regresión Logística es la más adecuada para detectar a quienes se van; la accuracy sola engaña por el desbalance. |
| Aryani y Pratama (2026), JSI, vol. 13(2) | Regresión Logística, SVM | Accuracy 80,70% (RL) vs 79,28% (SVM) | La Regresión Logística es más estable; las variables más influyentes son tenure, MonthlyCharges, tipo de contrato y tipo de internet. |
| Wanda (2024), tesis MSc, Strathmore University | RL, Naive Bayes, KNN, Random Forest, CatBoost | Reg. Logística: recall 80% | Se eligió la Regresión Logística por su recall, y sus coeficientes se usaron para sugerir acciones. |

**Qué se tomó de estos antecedentes:** el recall como KPI principal en vez de la accuracy, la Regresión Logística como modelo de referencia interpretable y una lista de variables clave para contrastar con el EDA propio.

### 4.4 Herramientas colaborativas

| Herramienta | Uso en el proyecto |
|---|---|
| **Git / GitHub** | Control de versiones del repositorio del equipo. Cada integrante trabaja en su parte y sube sus cambios con *commits* identificados, y el historial deja registro de quién hizo qué. Repositorio: *https://github.com/Abraham1439/Telco (rama `main`)* |
| **Jupyter Notebook** | Entorno reproducible: el código, los resultados y su explicación quedan juntos y cualquiera puede volver a ejecutarlos. |
| **Python** (pandas, scikit-learn, SciPy, matplotlib) | Manipulación de datos, pruebas estadísticas, modelos y gráficos. |

## 5. Preparación y análisis exploratorio de los datos (EDA)

Detalle completo, con código y salidas, en [`notebooks/01_EDA_Preparacion_Churn.ipynb`](notebooks/01_EDA_Preparacion_Churn.ipynb).

### 5.1 Calidad de los datos

| Revisión | Resultado | Acción |
|---|---|---|
| Valores nulos | 0 | — |
| Valores en blanco | 11 en `TotalCharges`, todos de clientes con `tenure = 0` (recién ingresados, ninguno abandonó) | Convertir a numérico e imputar **0**: aún no tienen facturación acumulada. Imputar la media inventaría una facturación que no existe. |
| Duplicados | 0 filas duplicadas y 0 `customerID` repetidos | — |
| Valores atípicos (regla 1,5 × IQR) | 0 en `tenure`, `MonthlyCharges` y `TotalCharges` | Se conservan todos los registros |
| Consistencia entre columnas | 100%: quien no tiene teléfono figura como "No phone service" y quien no tiene internet figura como "No internet service" en los 6 servicios asociados | Permite eliminar columnas duplicadas (5.4) |
| `TotalCharges` ≈ `tenure` × `MonthlyCharges` | Mediana de desviación 0%. 59 clientes con diferencia > ±20%, interpretados como cambios de plan | Se mantienen. `TotalCharges` es redundante con `tenure`. |

### 5.2 Variable objetivo

![Distribución de Churn](images/g1_distribucion_churn.png)

**26,5%** de los clientes abandona (1.869) y 73,5% se queda (5.174): un desbalance de 1 : 2,8. Un modelo que siempre prediga "no abandona" tendría 73,5% de accuracy con 0% de recall, por eso se evalúa con recall, precisión, F1 y PR-AUC.

### 5.3 Variables numéricas vs. Churn (respaldo con métricas)

Ninguna variable numérica es normal (prueba de D'Agostino, p ≈ 0). Por eso las diferencias se prueban con **Mann-Whitney U** (no paramétrica) y se mide el tamaño del efecto con la correlación rango-biserial (r).

| Variable | Grupo | Media | Mediana | Moda | Desv. est. | Mann-Whitney | Efecto r |
|---|---|---|---|---|---|---|---|
| `tenure` (meses) | No abandona | 37,57 | 38 | 72 | 24,11 | p = 2,4e-208 | −0,48 |
| | Abandona | 17,98 | **10** | **1** | 19,53 | | |
| `MonthlyCharges` (USD) | No abandona | 61,27 | 64,43 | 20,05 | 31,09 | p = 3,3e-54 | 0,24 |
| | Abandona | 74,44 | **79,65** | 74,40 | 24,67 | | |
| `TotalCharges` (USD) | No abandona | 2.549,91 | 1.679,52 | 0 | 2.329,95 | p = 5,7e-83 | −0,30 |
| | Abandona | 1.531,80 | 703,55 | 20,20 | 1.890,82 | | |

![Antigüedad vs Churn](images/g2_1_tenure_vs_churn.png)

- Quienes abandonan llevan una **mediana de 10 meses** como clientes, contra 38 meses de quienes se quedan, y la moda de quienes se van es **1 mes**. El efecto es mediano-grande.
- Quienes abandonan pagan una **mediana de USD 79,65**, contra USD 64,43 de quienes se quedan. El efecto es pequeño-mediano y **no es lineal** (ver 5.6).

### 5.4 Variables categóricas vs. Churn

Hay un gráfico por variable, con la tasa de churn de cada categoría, el número de clientes y la tasa global como referencia (gráficos 3.1 a 3.8 en `images/`). Para medir la asociación de cada variable categórica con el churn se usa la **V de Cramér**, con prueba chi-cuadrado:

![V de Cramér](images/g3_9_cramer_v.png)

| Variable | Tasa de churn por categoría | V de Cramér |
|---|---|---|
| Contrato | Mes a mes **42,7%** · Un año 11,3% · Dos años **2,8%** | **0,410** |
| Seguridad online | No 41,8% · Sí 14,6% · Sin internet 7,4% | 0,347 |
| Soporte técnico | No 41,6% · Sí 15,2% · Sin internet 7,4% | 0,343 |
| Internet | Fibra óptica **41,9%** · DSL 19,0% · Sin internet 7,4% | 0,322 |
| Método de pago | Cheque electrónico **45,3%** · Cheque por correo 19,1% · Transferencia 16,7% · Tarjeta 15,2% | 0,303 |
| Adulto mayor | Sí 41,7% · No 23,6% | 0,151 |
| Género | Mujer 26,9% · Hombre 26,2% | **0,009 (p = 0,49, no significativa)** |

![Contrato](images/g3_1_Contract.png)

### 5.5 Correlación (coeficiente adecuado a cada tipo de variable)

| Par de variables | Coeficiente | Justificación |
|---|---|---|
| Numérica – numérica | **Spearman** | Las variables no son normales; Spearman mide relaciones monótonas sin suponer normalidad ni linealidad. |
| Numérica – Churn (binaria) | **Punto-biserial** (+ Spearman como respaldo) | Es la correlación específica para una variable dicotómica. |
| Categórica – Churn | **V de Cramér** | Las dos variables son nominales. |

![Spearman](images/g4_correlacion_spearman.png)

- `tenure` y `TotalCharges` tienen ρ = **0,89**: son casi redundantes.
- Correlación con Churn: `tenure` −0,35 (punto-biserial) / −0,37 (Spearman); `MonthlyCharges` 0,19 / 0,18; `TotalCharges` −0,20 / −0,23. Todas significativas (p < 0,001).

### 5.6 Primer vs. último decil

![Deciles](images/g5_deciles.png)

| Variable de corte | D1 (decil más bajo) | D10 (decil más alto) |
|---|---|---|
| Antigüedad | 0–2 meses: **61,0% churn**, 96,7% mes a mes | 69–72 meses: **3,8% churn**, 2,0% mes a mes |
| Cargo mensual | USD 18–20: 8,7% churn, 3,3% adultos mayores | USD 103–119: 24,7% churn, **25,0% adultos mayores**, 100% fibra |

- La antigüedad tiene una relación **monótona**: el riesgo cae decil a decil.
- El cargo mensual **no tiene una relación lineal**. El churn máximo, entre 34% y 41%, está en los deciles 6 a 9 (USD 70–103), y baja en el D10 porque los clientes que más pagan suelen tener contratos largos: solo 29,5% del D10 es mes a mes. Es decir, "pagar más" se asocia a abandonar solo cuando va junto con un contrato mes a mes.
- Los adultos mayores se concentran en los planes caros. Esto se retoma en la evaluación de sesgos.

### 5.7 Transformación de los datos

| Paso | Detalle |
|---|---|
| Corrección de tipo | `TotalCharges` a numérico; 11 blancos imputados con 0 |
| Eliminación | `customerID` (sin valor predictivo) |
| Codificación binaria | Yes/No → 1/0 y Female/Male → 1/0, con un mapeo explícito |
| One-hot encoding | 10 variables multinivel con `drop_first=True` |
| **Eliminación de redundancias** | 7 columnas (`<servicio>_No internet service` y `MultipleLines_No phone service`), que son idénticas a `InternetService_No` y a `PhoneService`. Se verificó con `assert` antes de eliminarlas. Evita la multicolinealidad perfecta. Resultado: 23 variables predictoras más `Churn`. |
| **Escalado según la forma de la distribución** | `tenure` (skew 0,24, curtosis −1,39, acotada y aplanada) → **MinMaxScaler** · `MonthlyCharges` (skew −0,22, curtosis −1,26, bimodal y acotada) → **MinMaxScaler** · `TotalCharges` (skew **0,96**, asimétrica a la derecha) → **RobustScaler** (usa mediana e IQR). StandardScaler no corresponde porque ninguna variable es normal. |
| **Partición sin fuga de información** | 80% train (5.634) / 20% test (1.409), estratificada (26,5% de churn en ambos). El escalado se ajusta **solo con train**, dentro de un `Pipeline`. |
| Salida | `data/telco_churn_limpio.csv`: limpio y codificado, sin escalar. El escalado se aplica dentro de cada modelo. |

**Correcciones respecto a la EP1:** en la EP1 se usó StandardScaler para todas las variables y se ajustó con el dataset completo **antes** de dividir en train y test (fuga de información). Además, se mantenían las 7 columnas redundantes. Las tres cosas quedaron corregidas.

## 6. Metodología utilizada (CRISP-DM)

### 6.1 Fases

| Fase CRISP-DM | Qué se hizo | Entrega | Dónde |
|---|---|---|---|
| 1. Comprensión del negocio | Problema, objetivos y KPIs | EP1–EP2 | §1–3 · notebook 1 §3 |
| 2. Comprensión de los datos | Origen, antecedentes, calidad, consistencia, EDA con pruebas estadísticas, correlación adecuada a cada tipo de variable y deciles | EP1–EP2 | §4–5 · notebook 1 |
| 3. Preparación de los datos | Limpieza, codificación, eliminación de redundancias, escalado justificado, partición sin fuga y selección ética de variables | EP1–EP2 | §5.7 · notebook 1 §6 · notebook 2 §3 |
| 4. Modelamiento | Modelos base (Regresión Logística, Random Forest) y K-Means; **optimización de 6 modelos y 2 ensambles heterogéneos** | EP2 + **EP3** | §7–8 · notebooks 2 y 3 |
| 5. Evaluación | Validación cruzada, umbral y KPI de negocio; **validación cruzada repetida, pruebas estadísticas pareadas, curvas de aprendizaje, validación cruzada anidada, test con IC *bootstrap*, calibración y auditoría de sesgo** | EP2 + **EP3** | §9–10 · notebooks 2 y 3 |
| 6. Despliegue | Propuesta de puesta en producción y monitoreo con el modelo final | EP2 + **EP3** | §9.7 |

### 6.2 Protocolo de evaluación (EP3)

- **Mismos datos y misma partición** que la EP2: 80/20 estratificada con semilla 42 y las mismas 21 variables (sin `gender` ni `SeniorCitizen`).
- **Búsqueda de hiperparámetros** con validación cruzada estratificada de 5 particiones (`cv_busqueda`), **solo sobre train**, maximizando el **PR-AUC**.
  - Cambio respecto a la EP2: allí se optimizaba el F1 con umbral 0,5, pero después el umbral se ajustaba aparte. Es más coherente optimizar una métrica que no depende del umbral y fijar el umbral después con la regla de negocio.
- **Comparación de modelos** con otra validación cruzada, de 5 particiones × 3 repeticiones (`cv_eval`, con otra semilla). Así los modelos no se evalúan en las mismas particiones donde se eligieron sus hiperparámetros, y los 15 resultados pareados permiten probar si una diferencia es real.
- **El test no se usa para elegir** el modelo ni el umbral de la EP3: se evalúa al final. Es el mismo conjunto de prueba de la EP2, por lo que sus resultados ya se conocían.

## 7. Desarrollo de los modelos de aprendizaje automático

Los modelos base y la segmentación se desarrollaron en la EP2 ([`notebooks/02_Modelamiento_Churn.ipynb`](notebooks/02_Modelamiento_Churn.ipynb)) y se mantienen como punto de partida de la EP3.

### 7.1 Modelamiento supervisado (EP2)

**Selección de variables.** Se probó con validación cruzada (solo train) si quitar `gender` y `SeniorCitizen` empeoraba los modelos. No los empeora: el F1 de la Regresión Logística se mantiene en 0,629 y el del Random Forest pasa de 0,635 a 0,633. Por eso se entrenó **sin** esas dos variables (21 predictoras), y se guardaron solo para auditar sesgos.

**Línea base.** Predecir siempre "no abandona" da accuracy 0,735, recall 0 y PR-AUC 0,265. Es el piso que los modelos deben superar.

| | Modelo 1: Regresión Logística | Modelo 2: Random Forest |
|---|---|---|
| **Por qué** | Entrega una probabilidad y coeficientes interpretables (*odds ratio*) para explicar el riesgo de cada cliente; es el modelo con mejor recall en los antecedentes | Captura no linealidades e interacciones sin especificarlas (p. ej. cargo alto × contrato mes a mes, vista en los deciles); es un ensamble que reduce la varianza de un árbol individual |
| **Desbalance** | `class_weight="balanced"` | `class_weight="balanced"` |
| **Escalado** | Necesario (MinMax / Robust en el Pipeline) | No lo necesita; se mantiene el mismo Pipeline para comparar en igualdad de condiciones |
| **Hiperparámetros buscados** | `C` ∈ {0,01; 0,1; 1; 10}, `penalty` ∈ {l1, l2} | `max_depth` ∈ {None, 6, 10}, `min_samples_leaf` ∈ {1, 5, 10, 20}, `max_features` ∈ {sqrt, 0,5}; 300 árboles |
| **Búsqueda** | GridSearchCV, 5 particiones estratificadas, criterio F1 | Ídem |
| **Mejor configuración** | `C = 1`, `penalty = l1` | `max_depth = 10`, `min_samples_leaf = 10`, `max_features = 0,5` |

**Control del sobreajuste (Random Forest):** con `min_samples_leaf = 1` el F1 es 0,809 en train y 0,629 en validación (brecha de 0,18). Con `min_samples_leaf = 10` queda en 0,708 en train y 0,637 en validación (brecha de 0,07), y es la mejor configuración en validación.

### 7.2 Evaluación de los modelos base (EP2)

> Resultado de la EP2, que se usa como **línea de referencia** para la EP3. La elección del modelo final se actualiza en §9.

**Validación cruzada (5 particiones de train, media ± desviación):**

| Modelo | Recall | Precisión | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Regresión Logística | **0,803 ± 0,039** | 0,520 ± 0,019 | 0,631 ± 0,024 | 0,846 ± 0,013 | 0,660 ± 0,021 |
| Random Forest | 0,775 ± 0,021 | **0,541 ± 0,015** | 0,637 ± 0,016 | 0,845 ± 0,012 | 0,664 ± 0,020 |

**Conjunto de prueba (1.409 clientes no vistos, umbral 0,5):**

| Modelo | Accuracy | Recall | Precisión | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Línea base | 0,735 | 0,000 | 0,000 | 0,000 | 0,500 | 0,265 |
| Regresión Logística | 0,737 | 0,789 | 0,503 | 0,614 | 0,841 | 0,634 |
| Random Forest | 0,761 | 0,789 | 0,533 | 0,636 | 0,843 | 0,649 |

![Curvas ROC y PR](images/g8_curvas_roc_pr.png)

**Elección del modelo final: Regresión Logística.**
- El criterio se fijó **antes** de mirar test: gana el mayor PR-AUC en validación cruzada, y si la diferencia es menor que la desviación entre particiones, se considera empate y gana el modelo más interpretable.
- La diferencia fue 0,0045 frente a una desviación de 0,0205, es decir, un empate técnico.
- **Costo de esta decisión:** en test, el Random Forest detectó a los mismos 295 clientes con 34 falsas alarmas menos (258 vs 292). No se cambia la elección por ese resultado, porque elegir con el test haría optimista el desempeño reportado. El Random Forest queda guardado como alternativa para el piloto.

**Umbral de decisión.** Se eligió con predicciones fuera de muestra sobre train, sin usar test. La regla de negocio fue tomar el umbral más alto que detecte al menos 80% de los clientes que se van, y resultó **0,50** (recall fuera de muestra 0,803).
- En test, con ese umbral, el modelo detecta **295 de 374** clientes que se van (78,9%), genera 292 falsas alarmas, deja 79 sin detectar y pide contactar a **587 de 1.409** clientes (41,7%).
- Si se necesita asegurar el 80%, la alternativa es un umbral de 0,45: recall 0,829 en test, contactando a 642 clientes.

![Matrices de confusión](images/g7_matrices_confusion.png)

**KPI de negocio (costo evitado):** el modelo identifica a los clientes que concentran **USD 22.542 de los USD 27.215 mensuales en riesgo (82,8%)**. Como escenario ilustrativo, con supuestos explícitos que no vienen del dataset (USD 10 por contacto, 12 meses de permanencia), el beneficio neto anual sería positivo incluso con 10% de éxito de la campaña (USD 21.180). La tasa de éxito real debe medirse con un piloto.

**Capacidad de priorizar:** en el decil de mayor riesgo predicho abandona el **74,5%** de los clientes (*lift* ×2,8), contra 1,4% en el de menor riesgo. El **20% de clientes de mayor riesgo concentra el 50% de los abandonos**.

![Deciles de riesgo](images/g11_deciles_riesgo.png)

**Interpretación (variables más influyentes):**

![Importancia de variables](images/g10_importancia_variables.png)

| Variable | Regresión Logística (*odds ratio*) | Lectura |
|---|---|---|
| `tenure` | OR 0,04 (de 0 a 72 meses) | La variable más importante en ambos modelos: el riesgo cae fuertemente con la antigüedad |
| Contrato dos años / un año | OR 0,23 / 0,48 (vs mes a mes) | La palanca más fuerte que la empresa controla |
| Fibra óptica | OR 2,23 | Más del doble de *odds* que DSL |
| Cheque electrónico | OR 1,51 | Más riesgo que los pagos automáticos |
| Facturación electrónica | OR 1,41 | |
| Seguridad online / soporte técnico | OR 0,66 / 0,70 | Los servicios de protección retienen |
| `TotalCharges` | OR 1,83 | No se lee sola: está correlacionada con `tenure` (ρ = 0,89). A igual antigüedad, más gasto acumulado = más riesgo |
| `MonthlyCharges` | coeficiente 0 (lo eliminó la penalización l1) | Su información ya está en los servicios contratados |

En el Random Forest las 5 variables más importantes por permutación son `tenure`, fibra óptica, contrato de dos años, `TotalCharges` y contrato de un año. Los dos modelos coinciden con el EDA y con los antecedentes.

### 7.3 Modelamiento no supervisado: segmentación con K-Means

**Objetivo:** el modelo supervisado dice **a quién** contactar; la segmentación dice **qué oferta** darle según su perfil.

**Configuración:**
- **Variables:** las mismas 21 del modelo supervisado. **Churn no se usa** para formar los grupos, solo para describirlos después. `gender` y `SeniorCitizen` también se excluyen.
- **Escalado:** obligatorio, porque K-Means usa distancias. Se usa el mismo MinMax / Robust del EDA.
- **Elección de k:** con el método del codo, la silueta y la estabilidad frente a un clustering jerárquico de Ward (índice ARI).

![Selección de k](images/g12_seleccion_k.png)

| k | Silueta | ARI vs Ward |
|---|---|---|
| 2 | 0,193 | — |
| 3 | 0,155 | 0,538 |
| **4** | **0,155** | **0,632** |
| 5 | 0,143 | 0,584 |

**Por qué k = 4:**
- k = 2 tiene la mayor silueta, pero solo separa grupos con 20,9% y 30,2% de churn, lo que sirve poco para diseñar campañas.
- k = 4 tiene la misma silueta que k = 3, es el **más estable** (dos algoritmos distintos encuentran casi los mismos grupos) y desde ahí la inercia baja menos de 1.000 por cada segmento adicional.
- La silueta de 0,155 indica que los segmentos se solapan, algo esperable con datos mayormente binarios. Por eso se usan como **perfiles** y no como reglas exactas.

![Segmentos](images/g13_segmentos.png)

| Segmento | Perfil | Clientes | Churn | % del churn total | Ingreso mensual en riesgo | Acción propuesta |
|---|---|---|---|---|---|---|
| **0 — Nuevos en fibra sin contrato** | 13 meses, USD 84; 95,4% mes a mes; 95,7% fibra; 66,1% cheque electrónico; 12,2% con seguridad y soporte | 1.915 | **56,6%** | **57,9%** | USD 91.316 | **Prioridad 1:** migrar a contrato anual con descuento, incluir seguridad y soporte por algunos meses, incentivar el pago automático y un *onboarding* en los primeros meses |
| **3 — DSL intermedio** | 19 meses, USD 52; 65,1% mes a mes; clientes DSL; 42,8% con seguridad | 1.700 | 23,7% | 21,6% | USD 19.389 | **Prioridad 2:** paquetes de servicios de protección y paso a contrato anual |
| **1 — Leales premium** | 63 meses, USD 95; 47,8% con contrato de dos años; muchos servicios | 1.850 | 13,6% | 13,5% | USD 25.295 | Fidelización y renovación anticipada, sin descuentos masivos; vigilar a quienes el modelo marque como riesgo |
| **2 — Solo telefonía** | 96,7% sin internet; USD 20; 24 meses | 1.578 | 8,3% | 7,0% | USD 3.131 | Sin campaña de retención; oportunidad de vender internet |

El riesgo medio que asigna el modelo supervisado a cada segmento (0,770 · 0,406 · 0,262 · 0,169) sigue el mismo orden que el churn real. Los dos enfoques son **coherentes** entre sí. Las acciones son propuestas y deben validarse con un piloto.

## 8. Optimización de hiperparámetros y técnicas de ensamble

Detalle completo, con código y salidas, en [`notebooks/03_Optimizacion_Ensambles_Churn.ipynb`](notebooks/03_Optimizacion_Ensambles_Churn.ipynb).

### 8.1 Modelos y espacios de búsqueda

| Modelo | Hiperparámetros buscados | Estrategia | Mejor configuración |
|---|---|---|---|
| Regresión Logística | `C` ∈ 10⁻³…10² (11 valores, escala log), `penalty` ∈ {l1, l2} | Grid | `C = 10`, `l2` |
| Árbol de decisión | `max_depth` ∈ {3…10, None}, `min_samples_leaf` ∈ {1, 5, 10, 20, 50} | Grid | profundidad 8, hojas de 50 |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` (300 árboles) | Random (20) | profundidad 10, hojas de 20, `max_features = 0,7` |
| Bagging de árboles | `min_samples_leaf` del árbol base, `max_samples` (200 árboles) | Grid | hojas de 10, 50% de los datos por árbol |
| HistGradientBoosting | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` | Grid / Random / Halving | `learning_rate = 0,1`, 100 árboles de 8 hojas, hojas de 80 |
| AdaBoost | `n_estimators`, `learning_rate`, profundidad del árbol base | Grid | 300 tocones (profundidad 1), `learning_rate = 1` |

Todos usan `class_weight="balanced"` (como en la EP2), salvo AdaBoost, que no lo admite; su desbalance se corrige con el umbral.

**Patrón común:** en todos los modelos ganan las configuraciones **regularizadas** (hojas grandes, árboles poco profundos, pocas iteraciones). Los datos tienen una estructura simple, dominada por pocas variables fuertes.

### 8.2 Comparación de estrategias de búsqueda

Las tres estrategias se compararon con el mismo espacio, usando HistGradientBoosting, que es el modelo con más hiperparámetros.

![Estrategias de búsqueda](images/g14_estrategias_busqueda.png)

| Estrategia | Combinaciones | Tiempo* | Mejor PR-AUC |
|---|---|---|---|
| GridSearchCV | 32 (todas las de la grilla) | 36 s | **0,6629** |
| RandomizedSearchCV | 32 (al azar desde distribuciones continuas) | 58 s | 0,6614 |
| HalvingRandomSearchCV | 96 iniciales (139 en todas las rondas) | 111 s | 0,6591 |

\*En un computador de 2 núcleos; lo que importa es la proporción entre estrategias.

- Los tres resultados son **equivalentes**: la diferencia máxima (0,004) es menor que la variación entre particiones (≈ 0,02).
- Con un espacio chico, la grilla es suficiente y la más rápida.
- La búsqueda aleatoria escala mejor cuando hay muchos hiperparámetros.
- *Halving* conviene con datos grandes o modelos caros, que no es el caso con 5.634 clientes.

### 8.3 Curvas de validación y mejora por optimización

![Curvas de validación](images/g15_curvas_validacion.png)

- **Regresión Logística:** train y validación van casi juntas (brecha < 0,01). No sobreajusta, y su límite es la forma lineal.
- **Random Forest:** con hojas de 1 cliente memoriza (PR-AUC 0,92 en train frente a 0,654 en validación). La validación llega a su máximo con hojas de 20 clientes (0,667).
- **HistGradientBoosting:** el sobreajuste típico del *boosting*. Más allá de 100 árboles, train sigue subiendo y la validación cae.

![Defecto vs optimizado](images/g16_defecto_vs_optimizado.png)

| Modelo | PR-AUC por defecto | PR-AUC optimizado | Mejora | p (t corregida) | Brecha train-val (defecto → optimizado) |
|---|---|---|---|---|---|
| Árbol de decisión | 0,386 | 0,621 | **+0,235** | < 0,001 | 0,61 → 0,06 |
| Bagging de árboles | 0,558 | 0,662 | **+0,103** | < 0,001 | 0,44 → 0,11 |
| Random Forest | 0,611 | 0,663 | **+0,052** | < 0,001 | 0,39 → 0,09 |
| AdaBoost | 0,649 | 0,663 | **+0,014** | 0,016 | 0,01 → 0,01 |
| HistGradientBoosting | 0,650 | 0,661 | +0,012 | 0,13 | 0,21 → 0,06 |
| Regresión Logística | 0,660 | 0,661 | +0,001 | 0,29 | 0,005 → 0,005 |

La optimización es decisiva en los modelos de árboles, porque **controla el sobreajuste**. En la Regresión Logística casi no cambia nada.

### 8.4 Técnicas de ensamble implementadas

| Familia | Idea | Error que reduce | Implementación |
|---|---|---|---|
| ***Bagging*** | Muchos modelos en paralelo, cada uno con una muestra *bootstrap* distinta, y se promedian | Varianza | `BaggingClassifier`, `RandomForestClassifier` |
| ***Boosting*** | Modelos en secuencia, cada uno corrige los errores del anterior | Sesgo | `HistGradientBoostingClassifier`, `AdaBoostClassifier` |
| **Votación suave** | Promedio de las probabilidades de modelos de distinta familia | Errores no correlacionados | `VotingClassifier` (Reg. Logística + Random Forest + HGB) |
| ***Stacking*** | Una Regresión Logística (meta-modelo) aprende cuánto confiar en cada modelo, a partir de sus probabilidades fuera de muestra | Errores no correlacionados | `StackingClassifier` (mismos 3 modelos base) |

![Bagging](images/g17_bagging_n_arboles.png)

**Bagging:**
- Con solo 5 árboles, el Random Forest y el Bagging ya superan al mejor árbol individual optimizado (0,621).
- Desde unos 25–50 árboles el PR-AUC se estabiliza en ≈ 0,665. Agregar árboles no sobreajusta, solo estabiliza el promedio.

**Votación y stacking:**
- Los tres modelos base coinciden mucho: la correlación entre sus probabilidades va de 0,95 a 0,98.
- Aun así se equivocan en clientes distintos: de los 1.495 clientes de train que se van, 170 son detectados solo por uno o dos de ellos.
- El meta-modelo del *stacking* pesa casi igual la Regresión Logística (2,35) y el Random Forest (2,48), y poco a HGB (0,48). El aporte viene de **combinar un modelo lineal con uno de árboles**.

### 8.5 Comparación de todos los modelos (validación cruzada repetida 5×3)

![Comparación de ensambles](images/g18_comparacion_ensambles.png)

| Modelo | Tipo | PR-AUC | ROC-AUC | Desv. PR-AUC | Brecha train-val | Tiempo (15 ajustes) |
|---|---|---|---|---|---|---|
| Stacking | Ensamble heterogéneo | **0,6706** | 0,850 | 0,027 | 0,055 | 84 s |
| **Votación suave** | Ensamble heterogéneo | **0,6696** | 0,849 | 0,027 | 0,058 | 19 s |
| AdaBoost | *Boosting* | 0,6628 | 0,847 | 0,027 | 0,015 | 11 s |
| Random Forest | *Bagging* | 0,6628 | 0,845 | 0,029 | 0,092 | 17 s |
| Bagging de árboles | *Bagging* | 0,6615 | 0,843 | 0,027 | 0,113 | 13 s |
| HistGradientBoosting | *Boosting* | 0,6614 | 0,845 | 0,026 | 0,059 | 3 s |
| Regresión Logística | Individual | 0,6607 | 0,846 | 0,023 | 0,005 | 1 s |
| Árbol de decisión | Individual | 0,6208 | 0,833 | 0,028 | 0,061 | 1 s |

**Aporte de los ensambles:**
- **De una sola familia:** todos superan ampliamente al árbol individual (+0,04 de PR-AUC), pero quedan empatados con la Regresión Logística (p > 0,8).
- **Heterogéneos (votación y *stacking*):** son los únicos que mejoran sobre todos los demás. Suman +0,009 y +0,010 frente a la Regresión Logística y le ganan en **12 de 15 particiones**.
- La prueba t frecuentista corregida (Nadeau y Bengio, 2003) no llega a la significancia (p = 0,25 y 0,18). Es una prueba conservadora con particiones solapadas. Por eso la selección (§9.2) usa una comparación bayesiana, que dice **qué tan probable** es la mejora.

## 9. Evaluación de resultados y selección del modelo final

### 9.1 Capacidad de generalización

![Curvas de aprendizaje](images/g19_curvas_aprendizaje.png)

| Evidencia | Resultado |
|---|---|
| **Brecha train–validación** (PR-AUC) | 0,058 en el modelo final (votación). Es menor que la del Random Forest (0,092) y la del Bagging (0,113), y en ningún modelo optimizado supera 0,12 |
| **Curvas de aprendizaje** | La Regresión Logística se estanca en ≈ 0,66 desde unos 1.000 clientes (sesgo alto, más datos no la mejoran). Los ensambles siguen mejorando al final de la curva (la votación pasa de 0,640 a 0,671), así que se beneficiarían de más historia |
| **Validación cruzada anidada** | Regresión Logística 0,6622 ± 0,027 y HGB 0,6620 ± 0,025, prácticamente iguales al `best_score_` de la búsqueda (diferencia ≤ 0,002). La búsqueda **no infló** las estimaciones |
| **Validación frente a test** | El modelo final baja de 0,670 (validación) a 0,658 (test). Casi todos los modelos bajan entre 0,01 y 0,03, así que este test es algo más difícil que el promedio de las particiones |
| **Estabilidad** | Desviación del PR-AUC entre particiones de 0,023 a 0,029 en todos los modelos |

### 9.2 Criterio de selección y elección del modelo final

La EP2 terminó en un empate técnico decidido con una regla binaria. Para la EP3 se usa la **prueba t bayesiana correlacionada** (Benavoli et al., 2017), que entrega tres probabilidades: que un modelo sea mejor, que sean equivalentes o que sea peor. "Equivalentes" significa que la diferencia de PR-AUC queda dentro de ±0,005 (la región de equivalencia práctica o ROPE, ≈ 0,75% del PR-AUC).

1. Se parte del modelo con **mayor PR-AUC** en la validación cruzada repetida.
2. El modelo complejo se mantiene **solo si "es mejor" es lo más probable frente a cada modelo más simple**. Si no, se baja al más simple y se repite. El orden de simplicidad es: Regresión Logística < Árbol < modelos de una familia < Votación < Stacking.
3. **Verificación de negocio:** el modelo debe alcanzar un recall ≥ 80% con predicciones fuera de muestra.

![Selección](images/g20_seleccion_modelo.png)

**Resultado:**
- El *stacking* y la votación son **equivalentes** (probabilidad 1,00), así que la complejidad extra del *stacking* no se justifica.
- La **votación suave** es mejor que cada alternativa más simple:
  - **70%** de probabilidad frente a la Regresión Logística, con solo **4%** de que sea peor.
  - Entre 63% y 79% frente a los ensambles de una familia.
- En la verificación de negocio alcanza un recall fuera de muestra de 0,811, contactando al 41,4% de los clientes. Umbral elegido: **0,49**, con la misma regla de la EP2 (el más alto que detecta ≥ 80% de los que se van, sin usar test).

**Análisis de sensibilidad:** con una ROPE de 0,0025 o 0,005 se elige la votación. Con 0,01 se elegiría la Regresión Logística. Se mantiene 0,005 por tres razones:
- El riesgo de que la votación sea peor es bajo (4%).
- El costo de la complejidad es mínimo: se entrena en segundos y se calcula una vez al mes.
- No se pierde la explicación del modelo: la Regresión Logística sigue dentro del ensamble.

### 9.3 Evaluación final en test y comparación con el modelo de la EP2

![Final vs EP2](images/g21_final_vs_ep2_test.png)

| Modelo (test, umbral propio) | PR-AUC | ROC-AUC | Recall | Precisión | F1 | Contactados |
|---|---|---|---|---|---|---|
| Modelo EP2 (Reg. Logística, umbral 0,50) | 0,634 | 0,841 | 0,789 | 0,503 | 0,614 | 587 |
| **Votación suave (umbral 0,49)** | **0,658** | **0,847** | **0,821** | **0,516** | **0,634** | 595 |

**Intervalos de confianza 95%** (*bootstrap* pareado, 2.000 remuestreos del test):

| Métrica | Votación suave | Modelo EP2 | Diferencia | % de remuestreos en que la votación es mejor |
|---|---|---|---|---|
| PR-AUC | 0,657 [0,604 – 0,706] | 0,634 [0,577 – 0,685] | **+0,024 [+0,006 – +0,041]** | 99,7% |
| Recall | 0,821 [0,779 – 0,858] | 0,788 [0,744 – 0,828] | **+0,032 [+0,008 – +0,057]** | 99,5% |
| Precisión | 0,515 [0,475 – 0,555] | 0,502 [0,462 – 0,543] | +0,013 [−0,001 – +0,027] | 96,8% |
| Beneficio neto 20% | USD 48.800 | USD 48.120 | +USD 679 [−347 – +1.710] | 90,4% |

- **Matrices de confusión:** la votación detecta **12 abandonos más** (307 contra 295), con 4 falsas alarmas menos y solo 8 contactos más.
- **Calibración:** los dos modelos **sobreestiman** el riesgo por usar `class_weight="balanced"` (Brier 0,163 contra 0,169). Esto no afecta el orden de los clientes ni el umbral. Si se quisiera usar la probabilidad como un valor literal, habría que calibrarla (`CalibratedClassifierCV`).
- **Todos los ensambles** superan a las Regresiones Logísticas en test (PR-AUC 0,650 a 0,662, contra 0,630 a 0,634). HGB tuvo el mejor PR-AUC en test, pero la elección **no se cambia** con el test.

### 9.4 KPIs de negocio del modelo final (test)

| KPI | Modelo EP2 | **Votación suave (EP3)** |
|---|---|---|
| Recall (meta ≥ 80%) | 78,9% ✗ | **82,1% ✓** |
| Precisión | 50,3% | 51,6% |
| Clientes a contactar | 587 de 1.409 (41,7%) | 595 de 1.409 (42,2%) |
| Ingreso mensual en riesgo identificado | 82,8% (USD 22.542) | **84,0% (USD 22.859)** |
| Beneficio neto anual, éxito 10% / 20% / 30% | USD 21.180 / 48.231 / 75.281 | **USD 21.481 / 48.913 / 76.344** |
| Lift del 10% de mayor riesgo | ×2,80 | ×2,88 |

Supuestos del beneficio, que no vienen del dataset: USD 10 por contacto y 12 meses de permanencia de un cliente retenido. Escalado a la base completa (7.043 clientes), el modelo final aporta unos **USD 3.400 más al año** que el de la EP2, en el escenario de 20% de éxito.

### 9.5 Interpretación del modelo final

![Importancia](images/g22_importancia_final.png)

- La importancia por permutación del modelo final y la del modelo de la EP2 tienen una correlación de Spearman de **0,82**. Sus 5 variables principales son `tenure`, fibra óptica, contrato de dos años, contrato de un año y "sin internet".
- La votación depende menos de `tenure` y más de la **fibra óptica** y del **contrato**. También recupera información de `MonthlyCharges`, que la penalización l1 de la EP2 había descartado, lo que calza con la interacción entre el cargo mensual y el contrato vista en los deciles.
- La explicación por *odds ratio* de §7.1 sigue siendo válida para el área comercial.

### 9.6 Desempeño por segmento (K-Means de la EP2)

| Segmento | Clientes (test) | Churn real | % a contactar | Recall | % de los contactos |
|---|---|---|---|---|---|
| 0 · Nuevos en fibra sin contrato | 392 | 54,6% | 95,7% | **98,1%** | **63,0%** |
| 3 · DSL intermedio | 341 | 24,9% | 36,1% | 70,6% | 20,7% |
| 1 · Leales premium | 355 | 13,0% | 17,2% | 47,8% | 10,3% |
| 2 · Solo telefonía | 321 | 9,0% | 11,2% | 51,7% | 6,1% |

El modelo concentra los contactos donde está el problema. En los segmentos de bajo churn su recall es menor, y ahí conviene la acción por segmento (fidelización, o venta de internet en el segmento de solo telefonía).

### 9.7 Despliegue (propuesta actualizada)

1. **Puntaje mensual:** cargar `models/modelo_final_ep3.joblib` (incluye el escalado y los 3 modelos base) y calificar a los clientes activos con los datos limpios del notebook 1.
2. **Lista para el CRM:** clientes con probabilidad ≥ 0,49 (`models/config_modelo_final_ep3.json`), ordenados por riesgo y con su segmento (`models/segmentacion_kmeans.joblib`) y la oferta sugerida.
3. **Piloto A/B:** grupo contactado frente a grupo de control, para medir la tasa de éxito real. El modelo de la EP2 sirve como comparación.
4. **Monitoreo:**
   - Recall y precisión mensuales con los abandonos reales.
   - *Drift* de las variables.
   - Reentrenamiento trimestral, repitiendo la búsqueda de hiperparámetros, que la validación cruzada anidada mostró que es estable.
   - Auditoría de sesgo por género y edad en cada reentrenamiento.

## 10. Evaluación de sesgos, ética y privacidad

**Privacidad**
- El dataset no tiene identificadores directos (nombre, RUT, dirección, teléfono). `customerID` es un código sin significado, y los datos son **ficticios**.
- En un caso real con clientes en Chile aplicaría la **Ley 19.628** sobre protección de la vida privada y la **Ley 21.719**, que la actualiza: usar solo los datos necesarios para la retención, informar la finalidad y resguardar los datos de facturación.

**Sesgo demográfico (medido)**
- **Género:**
  - No se asocia al churn (V = 0,009, p = 0,49) y su proporción es pareja en todos los deciles y segmentos. Se excluyó del modelo sin costo de desempeño.
  - El modelo marca como riesgo a 41,7% de los hombres y 41,6% de las mujeres, con recall de 0,796 y 0,782: **trato equivalente**.
- **Edad (`SeniorCitizen`):**
  - Se excluyó del modelo, pero el modelo igual marca como riesgo a 67,1% de los adultos mayores, contra 36,9% del resto, a través del tipo de plan: en el decil de mayor riesgo hay 31,2% de adultos mayores, contra 5,0% en el de menor riesgo.
  - Esto es coherente con su churn real (44,1% vs 23,3%), y las marcas son más acertadas para ese grupo (precisión 0,611 vs 0,466).
  - La brecha está en el recall: 0,929 para adultos mayores y 0,739 para el resto, así que el grupo con menos cobertura es el de los **no** adultos mayores.
  - Como la acción es **ofrecer un beneficio**, no perjudica al cliente. Con n = 222 adultos mayores en test, estas cifras deben monitorearse con más datos.

**Sesgo de representación**
- Los datos son de **una empresa ficticia de California**, de un solo trimestre y de un año no informado. No representan el mercado chileno: habría que reentrenar el modelo con datos locales antes de usarlo.

**Sesgo por desbalance**
- Se abordó con `class_weight="balanced"`, métricas centradas en la clase minoritaria y un umbral elegido según la meta de recall.

**Uso responsable**
- El modelo apoya la decisión de **ofrecer beneficios** de retención. No debe usarse para perjudicar a clientes, por ejemplo subiendo precios a quienes se predice que no se irán o negando servicios.

**Actualización EP3 (modelo final, test)**
- **Género:**
  - El modelo marca como riesgo a 42,9% de los hombres y 41,5% de las mujeres.
  - El recall mejora en ambos grupos frente a la EP2 (0,845 y 0,798), pero la brecha entre ellos sube de 1,4 a 4,7 puntos, unos 9 clientes de cerca de 190 abandonos por grupo.
  - Con este tamaño de muestra no es concluyente, pero queda como punto a **monitorear** en el piloto.
- **Edad:**
  - Se repite el patrón de la EP2: el modelo marca al 67,1% de los adultos mayores frente al 37,6% del resto, coherente con su churn real (44,1% frente a 23,3%).
  - El recall mejora en ambos grupos (0,939 y 0,779).
  - Como la acción es ofrecer un beneficio, no perjudica al cliente.
- **Ensambles y explicabilidad:** un ensamble es menos transparente que una Regresión Logística. Se mitiga con la importancia por permutación (§9.5), con la Regresión Logística dentro del ensamble y con la regla de que el modelo solo **recomienda** contactar: la decisión final y la oferta las define el área comercial.

## 11. Conclusiones, limitaciones y recomendaciones

**Conclusiones**
- **Datos y factores de riesgo (EP1–EP2):**
  - La calidad de los datos es buena.
  - Los factores de riesgo son el contrato mes a mes, la poca antigüedad, la fibra óptica, el pago con cheque electrónico y no tener seguridad online ni soporte técnico.
  - El cargo mensual sube el riesgo solo cuando va con contrato mes a mes.
- **Optimización (EP3):** es decisiva en los modelos de árboles (+0,05 a +0,24 de PR-AUC al controlar el sobreajuste) e irrelevante en la Regresión Logística. Las tres estrategias de búsqueda llegan al mismo resultado; con un espacio chico, la grilla es la más eficiente.
- **Ensambles (EP3):**
  - Cada ensamble de una sola familia supera al árbol individual, pero empata con la Regresión Logística.
  - El aporte real viene de **combinar familias distintas** (lineal + *bagging* + *boosting*): la votación y el *stacking* son los mejores modelos.
  - El *stacking* no mejora a la votación y cuesta 4,4 veces más.
- **Generalización (EP3):** el modelo final tiene una brecha moderada entre train y validación (0,058). La validación cruzada anidada confirma que la búsqueda no infló las estimaciones, y en test mantiene un desempeño cercano al de validación.
- **Solución óptima (EP3):** la **votación suave**, elegida con un criterio explícito y con análisis de sensibilidad.
  - En test detecta al **82,1%** de los abandonos, **cumpliendo la meta del 80%** que el modelo de la EP2 no alcanzaba (78,9%).
  - Identifica el **84,0%** del ingreso en riesgo contactando al 42% de la base.
  - Su mejora sobre la EP2 tiene intervalos de confianza que excluyen el cero (PR-AUC +0,024; recall +3,2 puntos).
- **Segmentación:** el segmento "nuevos en fibra sin contrato" concentra el 63% de los contactos del modelo final, y ahí el modelo detecta al 98% de los abandonos.

**Recomendaciones de negocio**
1. **Implementar la votación suave** para el puntaje mensual (umbral 0,49), validándola con un **piloto A/B** contra el modelo de la EP2.
2. **Pasar a contrato anual** a los clientes mes a mes de alto riesgo, que es la palanca más fuerte (OR 0,48 para un año y 0,23 para dos años).
3. **Actuar en los primeros meses:** el 61% de los clientes con 0 a 2 meses abandona. Conviene un *onboarding* para clientes nuevos de fibra.
4. **Incluir seguridad online y soporte técnico** en las ofertas y **promover el pago automático**.
5. **Investigar la experiencia del servicio de fibra óptica**, que es la segunda variable más importante del modelo final.
6. **En los segmentos de bajo churn**, aplicar acciones por segmento en vez de depender del puntaje individual.
7. **Reunir más historia de clientes:** los ensambles siguen mejorando con más datos.

**Limitaciones**
- El conjunto de prueba es el mismo de la EP2, así que no es una muestra completamente nueva. Conviene confirmar los resultados con datos nuevos en el piloto.
- El intervalo de confianza 95% del recall (77,9% a 85,8%) incluye valores bajo la meta del 80%.
- La mejora del ensamble es **pequeña** (≈ 0,01 de PR-AUC en validación y 0,024 en test). Con una exigencia de relevancia mayor (ROPE de 0,01), la Regresión Logística sería suficiente.
- Las probabilidades están sobreestimadas por el balanceo de clases. Sirven para ordenar a los clientes, pero no como probabilidades literales sin calibrarlas antes.
- Los supuestos del beneficio (costo del contacto, tasa de éxito y permanencia) no vienen de los datos.
- Los datos son ficticios, de un solo trimestre y de otro país, y no tienen variables de calidad del servicio ni de contactos con atención al cliente.

## 12. Estructura del proyecto

```
Telco/
├── README.md                              Informe técnico (este documento)
├── requirements.txt                       Librerías necesarias para ejecutar el proyecto
├── .gitignore                             Archivos que no se versionan
├── data/
│   ├── Telco_Customer_Churn_Dataset.csv   Dataset original (IBM / Kaggle), 7.043 × 21
│   └── telco_churn_limpio.csv             Dataset limpio y codificado (lo genera el notebook 1)
├── notebooks/
│   ├── 01_EDA_Preparacion_Churn.ipynb     Origen de datos, calidad, EDA, preparación y ética (EP1-EP2)
│   ├── 02_Modelamiento_Churn.ipynb        Modelos base, K-Means, evaluación y sesgo (EP2)
│   └── 03_Optimizacion_Ensambles_Churn.ipynb  Optimización, ensambles, generalización y selección (EP3)
├── models/
│   ├── modelo_final_ep3.joblib            ★ Modelo final EP3: votación suave (Pipeline con escalado)
│   ├── config_modelo_final_ep3.json       ★ Modelo, umbral, hiperparámetros, supuestos y variables
│   ├── metricas_cv_ep3.csv                Métricas de los 8 modelos en validación cruzada 5×3
│   ├── metricas_test_ep3.csv              Métricas de todos los modelos en test
│   ├── busqueda_hiperparametros_ep3.csv   Todas las combinaciones probadas en las búsquedas
│   ├── modelo_regresion_logistica.joblib  Modelo de la EP2 (referencia)
│   ├── modelo_random_forest.joblib        Modelo alternativo de la EP2
│   ├── segmentacion_kmeans.joblib         Segmentación (Pipeline con escalado incluido)
│   ├── config_modelo_final.json           Configuración del modelo de la EP2
│   ├── metricas_test.csv                  Métricas de test de la EP2
│   └── perfil_segmentos.csv               Perfil de cada segmento
└── images/                                Gráficos generados por los notebooks
    ├── g1 … g5, forma_distribuciones, escalado_antes_despues   (notebook 1)
    ├── g6 … g13                                                 (notebook 2)
    └── g14 … g22                                                (notebook 3)
```

## 13. Cómo reproducir el proyecto

Requisitos: Python 3.11 o superior.

```bash
# 1. Clonar el repositorio, entrar a la carpeta
git clone https://github.com/Abraham1439/Telco
cd Telco

# 2. (Recomendado) crear un entorno virtual
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar los notebooks EN ORDEN (el 2 usa lo que genera el 1, y el 3 usa lo que generan el 1 y el 2)
cd notebooks
jupyter notebook
#   01_EDA_Preparacion_Churn.ipynb           -> Kernel > Restart & Run All
#   02_Modelamiento_Churn.ipynb              -> Kernel > Restart & Run All
#   03_Optimizacion_Ensambles_Churn.ipynb    -> Kernel > Restart & Run All
```

Para ejecutar los notebooks sin abrir Jupyter:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_EDA_Preparacion_Churn.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Modelamiento_Churn.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_Optimizacion_Ensambles_Churn.ipynb
```

- Los notebooks usan rutas relativas (`../data`, `../images`, `../models`), así que deben ejecutarse desde la carpeta `notebooks/`.
- Todos los procesos aleatorios usan semillas fijas (`RANDOM_STATE = 42`; la validación cruzada de comparación usa la semilla 2026).
- **Tiempos:** el notebook 2 tarda unos 4 minutos. El notebook 3 tarda unos **15 minutos en un computador de 2 núcleos** (menos con más núcleos, porque usa `n_jobs=-1`), por las búsquedas de hiperparámetros, el *stacking* y la validación cruzada anidada.
- Los resultados de este informe se obtuvieron con Python 3.13, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1 y matplotlib 3.11.2. `scikit-learn` está fijado en 1.9.1 porque con otra versión los modelos de árboles pueden dar resultados levemente distintos.

## 14. Referencias

- IBM Samples Team (2019). *Telco customer churn (11.1.3+)*. IBM Community, Cognos Analytics. https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113
- BlastChar. *Telco Customer Churn* [dataset]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Zhu, Z. (2023). Customer Churn Prediction Based on Big Data and Machine Learning Approaches. *Proceedings of ICFIED 2023*, AEBMR vol. 237, pp. 4–15. Atlantis Press. https://www.atlantis-press.com/article/125986801.pdf
- Aryani, L. D. y Pratama, H. P. (2026). Classification of Telecommunication Customer Churn Using Logistic Regression and Support Vector Machine. *JSI Universitas Suryadarma*, 13(2), 272–280. https://journal.universitassuryadarma.ac.id/index.php/jsi/article/view/2069
- Wanda, R. K. (2024). *A Customer churn prediction and corrective action suggestion model for the telecommunications industry using predictive analytics* (tesis MSc). Strathmore University. https://su-plus.strathmore.edu/items/e0b0fada-f53a-4dc2-ae95-218dc83525a1
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.
- Ley N° 19.628 sobre Protección de la Vida Privada (Chile) y Ley N° 21.719 que la modifica.
- Nadeau, C. y Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52, 239–281.
- Corani, G. y Benavoli, A. (2015). A Bayesian approach for comparing cross-validated algorithms on multiple data sets. *Machine Learning*, 100, 285–304.
- Benavoli, A., Corani, G., Demšar, J. y Zaffalon, M. (2017). Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. *Journal of Machine Learning Research*, 18(77), 1–36.
- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140. · Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
- Freund, Y. y Schapire, R. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119–139.
- Wolpert, D. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
- scikit-learn developers. *User Guide: Ensembles; Tuning the hyper-parameters of an estimator; Nested versus non-nested cross-validation*. https://scikit-learn.org/stable/user_guide.html