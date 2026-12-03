# ===========================================================================
# UIII Act 10: Aprendizaje Semisupervisado - Deteccion de Desercion Escolar
# Alumno: Marco Morquecho | NC: 1440 | Lista: 43 (Ejercicio No. 43)
# ===========================================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

os.makedirs('datos-1440', exist_ok=True)
os.makedirs('img-1440', exist_ok=True)

print('===================================================================')
print('UIII Act 10: Deteccion de Desercion Escolar Universitaria (Ej. 43)')
print('Alumno: Marco Morquecho | NC: 1440 | Lista: 43')
print('===================================================================')

# 1. Carga y creacion del Dataset Asignado (Ejercicio No. 43)
# 0 = Continua, 1 = Riesgo Abandono, -1 = Sin etiquetar
datos_desercion = {
    'Alumno_ID': [f'ALU-{i:03d}' for i in range(1, 13)],
    'Asistencia_Pct': [92, 95, 45, 50, 90, 94, 88, 96, 48, 40, 52, 44],
    'Tareas_Entregadas_Pct': [90, 95, 30, 35, 88, 92, 85, 94, 28, 25, 38, 32],
    'Etiqueta': [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]
}

# Etiquetas reales de referencia para validar la precision final del modelo
etiquetas_reales = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])

df = pd.DataFrame(datos_desercion)
df.to_csv('datos-1440/desercion_escolar-1440.csv', index=False)

print('\n--- 1. RESUMEN DE ETIQUETAS INICIALES (DATASET EJERCICIO 43) ---')
resumen_ini = df['Etiqueta'].value_counts().rename({-1: 'Sin Etiquetar (-1)', 0: 'Continua (0)', 1: 'Riesgo Abandono (1)'})
print(resumen_ini.to_string())

# 2. Escalado de caracteristicas (Asistencia_Pct y Tareas_Entregadas_Pct)
X = df[['Asistencia_Pct', 'Tareas_Entregadas_Pct']]
y_semi = df['Etiqueta']
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 3. Entrenamiento Semisupervisado (Self-Training con threshold=0.85)
print('\n--- 2. AUTO-ENTRENAMIENTO SEMISUPERVISADO (threshold=0.85) ---')
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_semisupervisado = SelfTrainingClassifier(estimator=modelo_base, threshold=0.85, verbose=True)
modelo_semisupervisado.fit(X_escalado, y_semi)

df['Prediccion_Final'] = modelo_semisupervisado.predict(X_escalado)
df['Estado_Final'] = df['Prediccion_Final'].map({0: 'Continua', 1: 'RIESGO ABANDONO'})
df.to_csv('datos-1440/desercion_escolar-1440.csv', index=False)

print('\n--- 3. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---')
print(df['Estado_Final'].value_counts().to_string())
print('\nTabla completa de alumnos clasificados:')
print(df[['Alumno_ID', 'Asistencia_Pct', 'Tareas_Entregadas_Pct', 'Etiqueta', 'Estado_Final']].to_string(index=False))

# 4. Unica Grafica de Resultados con NC 1440 en archivo, titulo y pie
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
fig.suptitle('UIII Act 10 (Ej. 43): Deteccion de Desercion Escolar\nAlumno: Marco Morquecho | NC: 1440 | Lista: 43', fontsize=13, fontweight='bold')

sns.scatterplot(data=df, x='Asistencia_Pct', y='Tareas_Entregadas_Pct', hue='Etiqueta', palette={-1: 'lightgray', 0: 'dodgerblue', 1: 'crimson'}, s=120, ax=axes[0])
axes[0].set_title('1. Datos Iniciales (66.7% Sin Etiquetar) - NC: 1440')
axes[0].set_xlabel('Asistencia (%)')
axes[0].set_ylabel('Tareas Entregadas (%)')

sns.scatterplot(data=df, x='Asistencia_Pct', y='Tareas_Entregadas_Pct', hue='Estado_Final', palette={'Continua': 'dodgerblue', 'RIESGO ABANDONO': 'crimson'}, s=120, ax=axes[1])
axes[1].set_title('2. Resultado Semisupervisado Propagado - NC: 1440')
axes[1].set_xlabel('Asistencia (%)')
axes[1].set_ylabel('Tareas Entregadas (%)')

fig.text(0.5, 0.015, 'Evidencia UIII Act 10 | Alumno: Marco Morquecho | NC: 1440 | Lista: 43', ha='center', fontsize=10, style='italic', color='dimgray')
plt.tight_layout(rect=[0, 0.04, 1, 0.89])
plt.savefig('img-1440/resultado_desercion-1440.png', dpi=150)
plt.close()

# 5. Evaluacion de precision real con accuracy_score
acc = accuracy_score(etiquetas_reales, df['Prediccion_Final'])
cm = confusion_matrix(etiquetas_reales, df['Prediccion_Final'])
print('\n--- 4. EVALUACION DE PRECISION REAL (CON SOLO 4 ALUMNOS ETIQUETADOS) ---')
print(f'Precision Global (Accuracy): {acc * 100:.2f}%')
print(f'Matriz de Confusion -> TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}')
print(classification_report(etiquetas_reales, df['Prediccion_Final'], target_names=['Continua (0)', 'Riesgo Abandono (1)']))

# 6. Prueba de umbrales (0.85, 0.99 y 0.60)
print('--- 5. PRUEBA DE UMBRALES (0.85 vs 0.99 vs 0.60) ---')
for th in [0.85, 0.99, 0.60]:
    clf_th = SelfTrainingClassifier(estimator=RandomForestClassifier(n_estimators=100, random_state=42), threshold=th, verbose=False)
    clf_th.fit(X_escalado, y_semi)
    pred_th = clf_th.predict(X_escalado)
    acc_th = accuracy_score(etiquetas_reales, pred_th) * 100
    sin_etq = int(np.sum(clf_th.transduction_ == -1))
    print(f'Threshold={th:.2f} | Iteraciones={clf_th.n_iter_} | Sin etiquetar={sin_etq} | Precision={acc_th:.2f}%')

# 7. Evaluador de riesgo academico en tiempo real
def evaluar_alumno(asistencia_pct, tareas_pct):
    muestra = pd.DataFrame([[asistencia_pct, tareas_pct]], columns=['Asistencia_Pct', 'Tareas_Entregadas_Pct'])
    muestra_esc = scaler.transform(muestra)
    pred = int(modelo_semisupervisado.predict(muestra_esc)[0])
    conf = float(modelo_semisupervisado.predict_proba(muestra_esc)[0][pred]) * 100
    estado = 'ALERTA: RIESGO DE DESERCION' if pred == 1 else 'ALUMNO REGULAR (CONTINUA)'
    return estado, conf

print('\n--- 6. EVALUADOR DE ALUMNOS EN TIEMPO REAL ---')
for asist_u, tareas_u in [(42.0, 29.0), (93.0, 91.0), (51.0, 36.0), (87.0, 86.0)]:
    estado_u, conf_u = evaluar_alumno(asist_u, tareas_u)
    print(f'Consulta -> Asistencia: {asist_u}% | Tareas: {tareas_u}% => {estado_u} (Confianza: {conf_u:.2f}%)')

print("Marco morquecho NC 1440")
# ===========================================================================
# Alumno: Marco Morquecho | NC: 1440 | Lista: 43
# Fin del archivo detector_desercion-1440.py
# ===========================================================================
