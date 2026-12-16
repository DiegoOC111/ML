# Spotify Tracks · Examen final de Machine Learning

**Integrantes:** Cristbal Salcedo, Diego Ortiz y Esteban Zenteno.  
**Actualización:** 12 de diciembre de 2026.

Este proyecto sigue el trabajo del semestre. Para el examen revisamos mejor qué aportan el balanceo,
los parámetros y el umbral. Dejamos también los resultados que no mejoraron, porque son parte del análisis.
El cuaderno mantiene el nombre [ML_EV3_SpotifyTracks.ipynb](ML_EV3_SpotifyTracks.ipynb), pero su contenido
ya corresponde a esta revisión del examen. El código y sus resultados están dentro de ese archivo.

## 1. Problema, objetivos y KPIs · Fase 1

Queremos estimar la popularidad observada de canciones, reconocer las populares y describir perfiles
acústicos. Definimos popular como `popularity >= 50`, una decisión del proyecto. No significa calidad
musical ni permite asegurar que una canción será un éxito futuro.

| Objetivo | Indicador que usamos |
|---|---|
| Estimar popularidad | MAE frente a predecir la mediana de entrenamiento, junto con RMSE y R². |
| Reconocer canciones populares | F1 como principal. Accuracy, precisión, recall, ROC-AUC y AP completan la lectura. |
| Revisar una lista ordenada | Populares entre las primeras 500, precisión, recall y lift. Es un análisis secundario. |
| Describir perfiles | Silueta, tamaños, cobertura, atributos y estabilidad con ARI. |
| Comprobar mejoras | Referencia, pesos y ajuste con las mismas canciones y particiones. |

No fijamos una meta de F1 del 80% sin respaldo. El resultado se compara con referencias reales.

## 2. Fuente, calidad y patrones · Fase 2

Usamos [Spotify Tracks Dataset, publicado por Maharshi Pandya](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).
El CSV está incluido y tiene 114.000 filas y 21 columnas, contando una columna de índice. Hay audio,
género, artistas, duración y popularidad. Una canción puede aparecer en más de un género.

La limpieza quita 450 duplicados exactos excedentes, una fila incompleta y 720 identidades con
popularidad contradictoria. Al reunir los géneros quedan **89.020 canciones**, cerca del 23,6% populares.
Los indicadores de calidad pueden coincidir sobre la misma fila, no se suman todos como descartes.
El EDA muestra la distribución de popularidad y asociaciones con el audio. Son asociaciones, no causas.

Trabajamos con Python, pandas, Jupyter, scikit-learn y LightGBM. El cuaderno documentado y este README
son el material común para revisar el trabajo en grupo. Tener una sola versión activa evita presentar
tablas distintas. Las herramientas permiten compartir el procedimiento y repetir los cálculos.

## 3. Preparación y metodología · Fase 3

Ordenamos el trabajo con CRISP-DM: problema, datos, preparación, modelos, evaluación y cierre.
Conservamos la Fase 6 como mejoras y cierre, que es como se trabajó en el ramo. En el ciclo clásico
corresponde al despliegue, pero acá no implementamos un sistema en producción.

- Una fila por `track_id`, reuniendo sus géneros. El objetivo y el ID no entran como predictores.
- Ingeniería de características: duración logarítmica, número de artistas y palabras, indicadores de
  versión y banda sonora, y combinaciones como energía por bailabilidad.
- Imputación de faltantes, codificación de categorías y géneros, y estandarización con `StandardScaler`.
  No aplicamos Min-Max. Cada ajuste aprende esos pasos solo con su entrenamiento.
- División histórica: 53.412 canciones disponibles para entrenamiento, 17.804 para validación y
  17.804 para prueba. Los modelos base usan las mismas 16.000 de entrenamiento.
- Examen: CV sobre 6.000 de esas 16.000, ajuste final sobre 16.000 y reserva de 8.000. Las 6.000 no se
  suman a las 16.000. Se excluyen las dos reservas antiguas y las muestras acústicas ya utilizadas.
  Quedan 11.497 canciones en el resto del pool disponible, que no se usan en este nuevo ajuste.

La nueva reserva tiene 23,7% de populares. Es nueva respecto de los ajustes y comprobaciones anteriores,
pero pertenece al mismo catálogo ya explorado. Las pruebas antiguas quedan como antecedentes.

## 4. Comparación base · Fases 4 y 5

Conservamos cuatro regresores: lineal, árbol, Random Forest y SVR. Para clasificación están KNN,
Random Forest, Naive Bayes y logística. También comparamos K-Means y DBSCAN, incluyendo PCA.

SVR obtuvo el menor MAE de validación, aproximadamente 10,866, mientras Random Forest consiguió el
mejor R², cercano a 0,439. Por eso mostramos ambos criterios. Logística destacó por F1, cerca de 0,598.
Esas cifras vienen de las particiones históricas y no se restan de las cifras del examen como si fueran
la misma evaluación.

En la evaluación 3 también probamos XGBoost y LightGBM. Ese antecedente nos llevó a concentrar la nueva
búsqueda en logística y LightGBM. XGBoost queda como antecedente, no se vuelve a entrenar en este examen.
Random Forest es un ensamble de árboles y LightGBM es boosting. No añadimos Voting o Stacking.

## 5. Ajuste y generalización · Fase 6

Usamos cinco pliegues estratificados con las mismas canciones. Cada ajuste de la búsqueda aprende con
4.800 y valida en 1.200. Comparamos F1 medio a umbral 0,5, con ROC-AUC y AP para desempatar.
La imputación, el escalado y los pesos de clase se aprenden dentro de cada entrenamiento.

Grid prueba 5 configuraciones de logística y 8 de LightGBM. Random prueba 10 y 12, respectivamente.
Son 35 configuraciones evaluadas con cinco pliegues. Los rangos tienen los mismos límites, pero el
presupuesto es diferente. Comparamos candidatos, no demostramos que Random sea mejor que Grid.

| Familia | Búsqueda | Mejores parámetros explorados | F1 CV |
| --- | --- | --- | --- |
| Logística | Grid | C=1 | 0.5854 |
| Logística | Random | C=1.20672 | 0.5848 |
| LightGBM | Grid | learning_rate=0.03, min_child_samples=10, num_leaves=31 | 0.5814 |
| LightGBM | Random | learning_rate=0.0951265, min_child_samples=20, num_leaves=15 | 0.5861 |

Los parámetros que no se buscan se mantienen fijos. En LightGBM usamos 150 árboles, semilla 42 y dos
hilos. Ambas búsquedas usan `class_weight='balanced'`. Se compara aparte con el mismo modelo sin pesos.
Los pesos cambian la importancia de los errores, no agregan ni eliminan canciones. No usamos SMOTE.

| Modelo ajustado | F1 medio CV | Desviación entre pliegues | ROC-AUC |
| --- | --- | --- | --- |
| Logística | 0.5854 | 0.0128 | 0.8205 |
| LightGBM | 0.5861 | 0.0126 | 0.8224 |

LightGBM ajustado quedó primero en CV, por una diferencia pequeña frente a logística. La dispersión
entre pliegues es mayor que esa diferencia, así que no afirmamos superioridad estadística.

El Leave-P-Out de la entrega anterior queda explicado en el cuaderno: 12 canciones, `p=2`, 66 parejas y
10 canciones para entrenar cada ajuste. No lo usamos como estimación principal del examen ni repetimos
las 24 búsquedas antiguas. La pauta actual no exige hacerlo.

Las curvas de aprendizaje usan tres pliegues sobre las 16.000 canciones, con ajustes de 2.000, 6.000
y 10.000. Es un diagnóstico distinto a los cinco pliegues de selección. LightGBM pasa de una brecha
grande entre entrenamiento y validación con 2.000 canciones a una menor con 10.000. Todavía tiene más
brecha que logística. Más datos redujeron esa diferencia, pero no mejoraron siempre el F1 de validación.

| Características del elegido | F1 CV | ROC-AUC |
| --- | --- | --- |
| Completa | 0.5861 | 0.8224 |
| Sin ingeniería | 0.5765 | 0.8164 |
| Sin géneros | 0.4163 | 0.6730 |

La ingeniería aportó una mejora moderada en CV y quitar géneros produjo una caída mayor. Esto indica
que el clasificador depende bastante de información de género, no solo de sonido. Conservamos el
modelo completo. La ablación es un diagnóstico, no una elección hecha mirando la reserva.

Para el elegido probamos umbrales con predicciones OOF, una por canción fuera de su ajuste. Se fijó
**0,475** antes de abrir la reserva. Los datos OOF ya participaron en la elección de parámetros, así que
son de desarrollo. La reserva comprueba el proceso después. No demostramos calibración de probabilidades.

## 6. Resultados del examen

Todas las filas usan la misma reserva de 8.000 canciones. Las seis primeras separan pesos y parámetros
a umbral 0,5. La fila de umbral usa el candidato elegido en desarrollo. No cambiamos la selección al
mirar estas métricas.

| Modelo | Versión | Umbral | F1 | Accuracy | Precisión | Recall | ROC-AUC | AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logística | Sin pesos | 0.5000 | 0.4185 | 0.7999 | 0.6721 | 0.3038 | 0.8271 | 0.5957 |
| Logística | Con pesos | 0.5000 | 0.5872 | 0.7459 | 0.4774 | 0.7627 | 0.8295 | 0.5900 |
| Logística | Ajustado | 0.5000 | 0.5887 | 0.7402 | 0.4712 | 0.7843 | 0.8337 | 0.6042 |
| LightGBM | Sin pesos | 0.5000 | 0.4976 | 0.8195 | 0.7311 | 0.3771 | 0.8491 | 0.6564 |
| LightGBM | Con pesos | 0.5000 | 0.6034 | 0.7530 | 0.4870 | 0.7927 | 0.8470 | 0.6451 |
| LightGBM | Ajustado | 0.5000 | 0.6018 | 0.7509 | 0.4844 | 0.7943 | 0.8469 | 0.6454 |
| LightGBM | Elegido + umbral | 0.4750 | 0.5930 | 0.7311 | 0.4624 | 0.8265 | 0.8469 | 0.6454 |
| Referencia mayoritaria | Sin aprender atributos | 0.5000 | 0.0000 | 0.7630 | 0.0000 | 0.0000 | 0.5000 | 0.2370 |

| Modelo | Cambio F1 al ponderar | Cambio F1 al ajustar parámetros |
| --- | --- | --- |
| Logística | 0.1688 | 0.0015 |
| LightGBM | 0.1058 | -0.0016 |

**Qué pasó realmente:** ponderar las clases mejoró F1 y recall frente a las referencias sin pesos,
a costa de precisión. El ajuste de parámetros de logística mejoró F1 un poco. En LightGBM la mejora
vista en CV no se confirmó, su referencia con pesos obtuvo F1 0,6034 y el ajustado 0,6018 a umbral 0,5.

El umbral 0,475 subió recall a 0,8265, pero bajó precisión a 0,4624 y F1 a 0,5930. No fue una mejora
del criterio principal en la reserva. Lo registramos sin buscar otro umbral con estos resultados.
La matriz final tiene 4.282 verdaderos negativos, 1.822 falsas alarmas, 329 populares omitidas y
1.567 verdaderos positivos. Detectar muchas populares no significa que todas las marcadas lo sean.

El ensamble sí aporta una comparación útil: con pesos y umbral 0,5, LightGBM obtuvo F1 0,6034 frente
a 0,5872 de logística en las mismas canciones. Eso separa el aporte de la familia del efecto del
ajuste adicional. La diferencia observada no demuestra superioridad en cualquier otra muestra.

La referencia mayoritaria alcanza accuracy 0,763 sin detectar ninguna popular. Ese ejemplo muestra
por qué accuracy sola no nos sirve. ROC-AUC evalúa el orden de puntajes, F1 evalúa las etiquetas al
umbral elegido. No cambiamos de criterio solo porque otra métrica parezca mejor.

En la lista de 500 del candidato hay **401 populares**, frente a unas 119 esperadas al azar.
Es una comprobación secundaria de orden, no aceptación por oyentes.

Figuras: [curvas de aprendizaje](outputs/examen/curvas_aprendizaje.png),
[efecto del umbral](outputs/examen/umbral.png) y [ROC, precisión-recall y matriz](outputs/examen/diagnostico_final.png).

## 7. Segmentación y PCA

La muestra acústica tiene 6.000 canciones y diez atributos estandarizados. Se compararon K-Means
con k de 2 a 12 y 150 configuraciones de DBSCAN. Ninguna DBSCAN cumplió todos los filtros: entre 2 y
12 grupos, al menos 70% de cobertura, grupo menor de al menos 1%, mayor de como máximo 90% y silueta
definida. El ruido son canciones que no quedaron conectadas a una región densa con esos parámetros,
no canciones malas ni errores que deban borrarse.

En el examen, Grid y Random proponen ocho configuraciones de K-Means cada uno. Repetimos tres ajustes
con el 80% de las canciones y volvemos a aprender imputación, escala y centros. El ARI se calcula sobre
el 20% omitido. Mide acuerdo, no demuestra que los perfiles musicales sean verdaderos.

El mejor candidato k=2 con 15 inicios empata en silueta con la referencia de 20. Conservamos k=2,
`init='k-means++'` y `n_init=20`. La comprobación siguiente reutiliza las mismas 2.000 canciones de
clustering de EP3. Sus resultados ya se conocían, no es una nueva prueba ciega.

| Opción | Silueta | Davies-Bouldin | Calinski-Harabasz | ARI mediano |
| --- | --- | --- | --- | --- |
| Referencia k=2 | 0.2422 | 1.7004 | 496.1630 | 0.9685 |
| Detalle k=7 | 0.1727 | 1.5147 | 311.5111 | 0.9786 |

k=2 resume diferencias generales de energía, sonoridad, acusticidad e instrumentalidad. k=7 muestra
más detalle, incluyendo perfiles de voz hablada o mayor presencia de público. Los tamaños y las diez
variables están en el [mapa de perfiles](outputs/examen/perfiles_clustering.png). No son géneros oficiales.

Con PCA, dos componentes retienen aproximadamente 44,17% de la varianza y siete superan el 90%.
Una mejor silueta en 2D no prueba mejores grupos en 10D. Conservamos la comparación en una geometría
común y el control PCA10, que mantiene distancias y asignaciones. Las diez variables son la referencia.

## 8. Conclusiones, sesgos y recomendaciones

El aporte más claro al F1 vino de ponderar clases. No todos los ajustes mejoraron fuera de la CV.
El proceso seleccionó LightGBM ajustado, pero no tenemos evidencia para afirmar que sus cambios
superan a su referencia ponderada en F1. Esa referencia sigue siendo una comparación fuerte.
No renombramos al mejor de la reserva como ganador validado después de conocer sus resultados.

Las curvas sugieren mayor tendencia al sobreajuste en LightGBM, especialmente con pocas canciones.
La logística tiene menor brecha, pero eso no prueba que ya explique toda la popularidad. Pueden faltar
variables externas. La clasificación depende bastante del género y su alcance debe explicarse.

Con el candidato final, F1 es 0,599 en 6.073 canciones con algún artista visto y 0,575 en 1.927 sin
artistas vistos. Los grupos pueden tener diferencias de género y popularidad. Esto es una señal de
limitación, no una explicación causal. También revisamos canciones explícitas y sus tamaños de muestra.

Son metadatos publicados, no historiales privados de usuarios. Conservamos la fuente, no inferimos
atributos sensibles y no usamos popularidad como juicio sobre artistas. Hay sesgo de exposición,
selección del catálogo y posible representación desigual de géneros. El análisis académico no elimina
las condiciones de uso de la fuente. No afirmamos una auditoría completa de privacidad o equidad.

Recomendamos usar cada métrica según la pregunta, conservar referencias cuando los cambios no mejoren
y describir los grupos con sus atributos. No demostramos resultados futuros, causalidad, ingresos ni
preferencias de oyentes. Para comparar otra vez habría que fijar un nuevo protocolo antes de evaluar.
