# UIII Act 10: Continua Aprendizaje Supervisado — Detección de Deserción Escolar (`u3-p10-ml-img-1440`)
- **Alumno:** Marco Morquecho
- **Número de Control (NC):** 1440
- **Número de Lista:** 43 (Ejercicio No. 43: Detección de deserción escolar universitaria)
## univercidad
![alt text](image-2.png)
- **Código Principal:** [`detector_desercion-1440.py`](./detector_desercion-1440.py)
- **Dataset Generado:** [`datos-1440/desercion_escolar-1440.csv`](./datos-1440/desercion_escolar-1440.csv)

---

## 1. Estructura de Carpetas y Archivos

    u3-p10-ml-img-1440/
    ├── venv/                                # Entorno virtual aislado
    ├── datos-1440/
    │   └── desercion_escolar-1440.csv       # Dataset Ejercicio 43 generado automáticamente
    ├── img-1440/
    │   └── resultado_desercion-1440.png     # Gráfica única de resultados con NC 1440
    ├── detector_desercion-1440.py           # Código principal de Aprendizaje Semisupervisado
    ├── leeme-1440.md                        # Documentación detallada paso a paso con resultados
    └── requirements.txt                     # Dependencias congeladas del proyecto

---

## 2. Desarrollo Detallado Numerado Paso a Paso

1. **Preparación del Entorno Aislado (`u3-p10-ml-img-1440`):** Se configuró el entorno virtual de Python y se instalaron las dependencias `numpy`, `pandas`, `scikit-learn`, `matplotlib` y `seaborn`, registrando sus versiones exactas en `requirements.txt`.
2. **Construcción del Dataset Universitario (`datos-1440/desercion_escolar-1440.csv`):** Se implementó el **Ejercicio No. 43** con 12 registros estudiantiles (`ALU-001` a `ALU-012`), evaluando `Asistencia_Pct` y `Tareas_Entregadas_Pct`. Inicialmente solo 4 alumnos cuentan con diagnóstico confirmado (`ALU-001` y `ALU-002` como `0 = Continúa`; `ALU-003` y `ALU-004` como `1 = Riesgo Abandono`), mientras que los 8 restantes (`66.7%`) están marcados como `-1` (sin etiquetar).
3. **Estandarización de Variables (`StandardScaler`):** Se escalaron las columnas `Asistencia_Pct` y `Tareas_Entregadas_Pct` a media `0` y desviación estándar `1` para que ambas métricas académicas aporten el mismo peso matemático.
4. **Entrenamiento Semisupervisado (`SelfTrainingClassifier`):** Se utilizó un `RandomForestClassifier(n_estimators=100, random_state=42)` como estimador base dentro de `SelfTrainingClassifier(threshold=0.85)`, logrando propagar automáticamente las etiquetas a los 8 alumnos sin diagnóstico.
5. **Validación de Precisión Real (`accuracy_score`):** Al contrastar las predicciones finales contra las etiquetas reales de los 12 alumnos, el modelo alcanzó un **100.00% de exactitud** (`6` alumnos en `Continua` y `6` en `RIESGO ABANDONO`).
6. **Análisis de Sensibilidad de Umbrales (`0.85`, `0.99` y `0.60`):** Se comprobó que los tres umbrales mantienen una precisión del `100.00%` en este conjunto debido a la clara separación entre el grupo regular (asistencia `88%–96%`, tareas `85%–95%`) y el grupo en riesgo (asistencia `40%–52%`, tareas `25%–38%`).
7. **Evaluador Preventivo en Tiempo Real:** Se simularon 4 consultas nuevas de seguimiento tutoral, alertando automáticamente los perfiles con baja asistencia y baja entrega de tareas.

---

## 3. Resultados Ejecutados en Consola
![alt text](image.png)
![alt text](image-1.png)
```text
===================================================================

UIII Act 10: Deteccion de Desercion Escolar Universitaria (Ej. 43)

Alumno: Marco Morquecho | NC: 1440 | Lista: 43

===================================================================



--- 1. RESUMEN DE ETIQUETAS INICIALES (DATASET EJERCICIO 43) ---

Etiqueta

Sin Etiquetar (-1)     8

Continua (0)           2

Riesgo Abandono (1)    2



--- 2. AUTO-ENTRENAMIENTO SEMISUPERVISADO (threshold=0.85) ---

End of iteration 1, added 8 new labels.



--- 3. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---

Estado_Final

Continua           6

RIESGO ABANDONO    6



Tabla completa de alumnos clasificados:

Alumno_ID  Asistencia_Pct  Tareas_Entregadas_Pct  Etiqueta    Estado_Final

  ALU-001              92                     90         0        Continua

  ALU-002              95                     95         0        Continua

  ALU-003              45                     30         1 RIESGO ABANDONO

  ALU-004              50                     35         1 RIESGO ABANDONO

  ALU-005              90                     88        -1        Continua

  ALU-006              94                     92        -1        Continua

  ALU-007              88                     85        -1        Continua

  ALU-008              96                     94        -1        Continua

  ALU-009              48                     28        -1 RIESGO ABANDONO

  ALU-010              40                     25        -1 RIESGO ABANDONO

  ALU-011              52                     38        -1 RIESGO ABANDONO

  ALU-012              44                     32        -1 RIESGO ABANDONO



--- 4. EVALUACION DE PRECISION REAL (CON SOLO 4 ALUMNOS ETIQUETADOS) ---

Precision Global (Accuracy): 100.00%

Matriz de Confusion -> TN=6, FP=0, FN=0, TP=6

                     precision    recall  f1-score   support



       Continua (0)       1.00      1.00      1.00         6

Riesgo Abandono (1)       1.00      1.00      1.00         6



           accuracy                           1.00        12

          macro avg       1.00      1.00      1.00        12

       weighted avg       1.00      1.00      1.00        12



--- 5. PRUEBA DE UMBRALES (0.85 vs 0.99 vs 0.60) ---

Threshold=0.85 | Iteraciones=1 | Sin etiquetar=0 | Precision=100.00%

Threshold=0.99 | Iteraciones=1 | Sin etiquetar=8 | Precision=100.00%

Threshold=0.60 | Iteraciones=1 | Sin etiquetar=0 | Precision=100.00%



--- 6. EVALUADOR DE ALUMNOS EN TIEMPO REAL ---

Consulta -> Asistencia: 42.0% | Tareas: 29.0% => ALERTA: RIESGO DE DESERCION (Confianza: 100.00%)

Consulta -> Asistencia: 93.0% | Tareas: 91.0% => ALUMNO REGULAR (CONTINUA) (Confianza: 100.00%)

Consulta -> Asistencia: 51.0% | Tareas: 36.0% => ALERTA: RIESGO DE DESERCION (Confianza: 100.00%)

Consulta -> Asistencia: 87.0% | Tareas: 86.0% => ALUMNO REGULAR (CONTINUA) (Confianza: 100.00%)
```

---

## 4. Evidencia Gráfica (Marco Morquecho — NC: 1440)

![Resultado Detección de Deserción Escolar - Marco Morquecho NC 1440](./img-1440/resultado_desercion-1440.png)

---

**Elaborado por:** Marco Morquecho | **NC:** 1440 | **Lista:** 43
