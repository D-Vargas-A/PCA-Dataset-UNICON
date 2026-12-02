import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("1. Cargando y filtrando consumo de Bundoora (campus_id = 1)...")
df_cons = pd.read_csv(
    'building_consumption.csv',
    usecols=['campus_id', 'timestamp', 'consumption']
)
total_filas_cons = len(df_cons)
df_cons = df_cons[df_cons['campus_id'] == 1].copy()
df_cons['timestamp'] = pd.to_datetime(df_cons['timestamp']).dt.floor('15min')

# Sumar consumo de todos los medidores del campus en cada franja de 15 min
cons_15m = df_cons.groupby('timestamp')['consumption'].sum()
print(f"   -> Filas totales en archivo: {total_filas_cons:,} | Registros 15-min Bundoora: {len(cons_15m):,}")

print("2. Cargando clima de Bundoora y remuestreando de 1 min a 15 min...")
df_weather = pd.read_csv(
    'weather_data.csv',
    usecols=['campus_id', 'timestamp', 'air_temperature', 'relative_humidity']
)
df_weather = df_weather[df_weather['campus_id'] == 1].copy()
df_weather['timestamp'] = pd.to_datetime(df_weather['timestamp'])
weather_15m = (
    df_weather.set_index('timestamp')[['air_temperature', 'relative_humidity']]
    .resample('15min')
    .mean()
)

print("3. Cruzando consumo y clima, y construyendo Matriz X...")
df_merged = pd.concat([cons_15m, weather_15m], axis=1, join='inner').dropna()
df_merged['fecha'] = df_merged.index.date
df_merged['hora'] = df_merged.index.time

# Pivotar a 96 franjas por día y descartar días incompletos
matriz_consumo = df_merged.pivot(index='fecha', columns='hora', values='consumption').dropna()
fechas_validas = matriz_consumo.index

# Variables contextuales diarias
temp_media = df_merged.groupby('fecha')['air_temperature'].mean().loc[fechas_validas]
humedad_media = df_merged.groupby('fecha')['relative_humidity'].mean().loc[fechas_validas]
es_fin_de_semana = pd.Series(
    pd.to_datetime(fechas_validas).dayofweek.isin([5, 6]).astype(int),
    index=fechas_validas
)

matriz_x = matriz_consumo.copy()
matriz_x['temp_media'] = temp_media
matriz_x['humedad_media'] = humedad_media
matriz_x['es_fin_de_semana'] = es_fin_de_semana
matriz_x = matriz_x.dropna()
matriz_x.columns = matriz_x.columns.astype(str)

print(f"   -> Rango de fechas válidas: {matriz_x.index.min()} a {matriz_x.index.max()}")
print(f"   -> Matriz X final: n = {matriz_x.shape[0]} días x {matriz_x.shape[1]} columnas")

print("\n4. Ejecutando PCA con NumPy SVD (umbral >= 90% varianza)...")
X = matriz_x.values.astype(float)
medias_col = X.mean(axis=0)
desv_col = X.std(axis=0, ddof=0)
desv_col[desv_col == 0] = 1.0
X_scaled = (X - medias_col) / desv_col

# Descomposición en valores singulares (equivalente exacto a sklearn PCA)
U, S, Vt = np.linalg.svd(X_scaled, full_matrices=False)
n_samples = X_scaled.shape[0]
explained_variance = (S ** 2) / (n_samples - 1)
explained_variance_ratio = explained_variance / explained_variance.sum()
varianza_acumulada = np.cumsum(explained_variance_ratio)

k = int(np.argmax(varianza_acumulada >= 0.90) + 1)
var_explicada = varianza_acumulada[k - 1] * 100
print(f"   -> k = {k} componentes (explican el {var_explicada:.2f}% de la varianza)")

components = Vt[:k]
scores = X_scaled @ components.T

# Estadísticos T2 de Hotelling y SPE
T2 = np.sum((scores ** 2) / explained_variance[:k], axis=1)
X_reconstruido = scores @ components
SPE = np.sum((X_scaled - X_reconstruido) ** 2, axis=1)

umbral_T2 = np.percentile(T2, 99)
umbral_SPE = np.percentile(SPE, 99)

mask_T2 = T2 > umbral_T2
mask_SPE = SPE > umbral_SPE
mask_pca = mask_T2 | mask_SPE

dias_T2 = set(matriz_x.index[mask_T2])
dias_SPE = set(matriz_x.index[mask_SPE])
anomalias_pca = sorted(list(dias_T2.union(dias_SPE)))

print(f"   -> Umbral T² (P99): {umbral_T2:.2f} | Días marcados: {len(dias_T2)}")
print(f"   -> Umbral SPE (P99): {umbral_SPE:.2f} | Días marcados: {len(dias_SPE)}")
print(f"   -> TOTAL días únicos marcados por PCA: {len(anomalias_pca)}")

print("\n5. Calculando Línea Base (|z| > 3 en >= 8 franjas por día)...")
franjas = [c for c in matriz_x.columns if c not in ['temp_media', 'humedad_media', 'es_fin_de_semana']]
medias = matriz_x.groupby('es_fin_de_semana')[franjas].transform('mean')
desviaciones = matriz_x.groupby('es_fin_de_semana')[franjas].transform('std')

z_scores = np.abs((matriz_x[franjas] - medias) / desviaciones)
franjas_anomalas = (z_scores > 3).sum(axis=1)
dias_base = set(matriz_x.index[franjas_anomalas >= 8])
coincidencias = set(anomalias_pca).intersection(dias_base)

print(f"   -> Días marcados por Línea Base: {len(dias_base)}")
print(f"   -> Coincidencias exactas (PCA y Línea Base): {len(coincidencias)}")

print("\n6. Separando Días Atípicos Explicables vs. Anomalías Reales...")
cal = pd.read_csv('calender.csv')
cal['fecha'] = pd.to_datetime(cal['date']).dt.date
cal = cal.set_index('fecha')

p05_temp, p95_temp = np.percentile(matriz_x['temp_media'], [5, 95])

resumen_anomalias = []
for f in anomalias_pca:
    t_val = matriz_x.loc[f, 'temp_media']
    h_val = matriz_x.loc[f, 'humedad_media']
    fds = int(matriz_x.loc[f, 'es_fin_de_semana'])
    holiday = int(cal.loc[f, 'is_holiday']) if f in cal.index else 0
    exam = int(cal.loc[f, 'is_exam']) if f in cal.index else 0
    clima_extremo = (t_val <= p05_temp) or (t_val >= p95_temp)

    razones = []
    if holiday == 1:
        razones.append("Festivo")
    if exam == 1:
        razones.append("Exámenes")
    if clima_extremo:
        razones.append(f"Clima extremo ({t_val:.1f}°C)")

    categoria = "Atípico explicable" if razones else "Anomalía sin explicación"
    motivo = ", ".join(razones) if razones else "Sin causa contextual"
    origen = "Ambos" if (f in dias_T2 and f in dias_SPE) else ("T2" if f in dias_T2 else "SPE")

    resumen_anomalias.append({
        'fecha': f,
        'estadistico': origen,
        'temp_C': round(t_val, 1),
        'hum_%': round(h_val, 1),
        'fds': fds,
        'clasificacion': categoria,
        'motivo': motivo
    })

df_resumen = pd.DataFrame(resumen_anomalias)
print(df_resumen.to_string(index=False))
print("\nConteo final de clasificación:")
print(df_resumen['clasificacion'].value_counts())

print("\n7. Generando gráficas en 'figuras/'...")
os.makedirs('figuras', exist_ok=True)

# Gráfica 1: Varianza explicada
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(varianza_acumulada) + 1), varianza_acumulada * 100, marker='o', markersize=3, color='b')
plt.axhline(y=90, color='r', linestyle='--', label='Umbral 90%')
plt.axvline(x=k, color='g', linestyle='--', label=f'k={k} ({var_explicada:.2f}%)')
plt.title('Varianza Explicada Acumulada (UNICON - Bundoora)')
plt.xlabel('Número de Componentes')
plt.ylabel('Varianza Explicada (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figuras/varianza_explicada.png', dpi=300)
plt.close()

# Gráfica 2: Estadísticos T2 y SPE
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
ax1.plot(range(len(T2)), T2, label='T²', color='b', linewidth=0.9)
ax1.axhline(umbral_T2, color='r', linestyle='--', label=f'Umbral P99 ({umbral_T2:.2f})')
ax1.set_title('Estadístico T² de Hotelling (UNICON - Bundoora)')
ax1.set_xlabel('Días del dataset')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(range(len(SPE)), SPE, label='SPE', color='orange', linewidth=0.9)
ax2.axhline(umbral_SPE, color='r', linestyle='--', label=f'Umbral P99 ({umbral_SPE:.2f})')
ax2.set_title('Error de Predicción al Cuadrado - SPE (UNICON - Bundoora)')
ax2.set_xlabel('Días del dataset')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figuras/estadisticos_t2_spe.png', dpi=300)
plt.close()

# Gráfica 3: Proyección 2D
scores_2d = X_scaled @ Vt[:2].T

plt.figure(figsize=(8, 6))
plt.scatter(scores_2d[~mask_pca, 0], scores_2d[~mask_pca, 1], alpha=0.5, label='Días Normales', color='gray')
plt.scatter(scores_2d[mask_pca, 0], scores_2d[mask_pca, 1], color='red', label='Días Marcados (PCA)', marker='x')
plt.title('Proyección 2D del Consumo Eléctrico (UNICON - Bundoora)')
plt.xlabel(f'PC1 ({explained_variance_ratio[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({explained_variance_ratio[1]*100:.1f}%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figuras/proyeccion_2d.png', dpi=300)
plt.close()

print("\n✅ Proceso completado. Gráficas guardadas en 'Dataset UNICON/figuras/'.")

print("\n8. Análisis de sensibilidad al parámetro k (número de componentes)...")
valores_k = [1, 2, 3, 5, 10]
resultados_sensibilidad = []

for k_test in valores_k:
    comp_test = Vt[:k_test]
    scores_test = X_scaled @ comp_test.T
    
    T2_test = np.sum((scores_test ** 2) / explained_variance[:k_test], axis=1)
    X_rec_test = scores_test @ comp_test
    SPE_test = np.sum((X_scaled - X_rec_test) ** 2, axis=1)
    
    u_T2 = np.percentile(T2_test, 99)
    u_SPE = np.percentile(SPE_test, 99)
    
    d_T2 = set(matriz_x.index[T2_test > u_T2])
    d_SPE = set(matriz_x.index[SPE_test > u_SPE])
    d_total = d_T2.union(d_SPE)
    coinc_base = len(d_total.intersection(dias_base))
    
    resultados_sensibilidad.append({
        'k': k_test,
        'Varianza_%': round(varianza_acumulada[k_test - 1] * 100, 2),
        'Umbral_T2': round(u_T2, 2),
        'Umbral_SPE': round(u_SPE, 2),
        'Dias_T2': len(d_T2),
        'Dias_SPE': len(d_SPE),
        'Total_Unicos': len(d_total),
        'Coincidencia_Base': coinc_base
    })

df_sensibilidad = pd.DataFrame(resultados_sensibilidad)
print(df_sensibilidad.to_string(index=False))

# Gráfica 4: Sensibilidad de detecciones y varianza frente a k
fig, ax1 = plt.subplots(figsize=(8, 5))

color1 = 'tab:blue'
ax1.set_xlabel('Número de componentes principales (k)')
ax1.set_ylabel('Varianza Explicada Acumulada (%)', color=color1)
ax1.plot(df_sensibilidad['k'], df_sensibilidad['Varianza_%'], marker='o', color=color1, linewidth=2, label='Varianza (%)')
ax1.axhline(90, color='gray', linestyle='--', linewidth=1, label='Umbral 90% varianza')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_xticks(valores_k)
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
color2 = 'tab:red'
ax2.set_ylabel('Días detectados / Coincidencias', color=color2)
ax2.plot(df_sensibilidad['k'], df_sensibilidad['Total_Unicos'], marker='s', linestyle='-', color=color2, label='Total días PCA')
ax2.plot(df_sensibilidad['k'], df_sensibilidad['Coincidencia_Base'], marker='^', linestyle=':', color='tab:green', label='Coincidencia Línea Base')
ax2.tick_params(axis='y', labelcolor=color2)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

plt.title('Sensibilidad del modelo PCA respecto al parámetro k')
fig.tight_layout()
plt.savefig('figuras/sensibilidad_k.png', dpi=300)
plt.close()
print("✅ Tabla y gráfica 'figuras/sensibilidad_k.png' generadas.")