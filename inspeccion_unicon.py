import pandas as pd

print("=== 1. CAMPUS_META (COMPLETO) ===")
campus_meta = pd.read_csv('campus_meta.csv')
print(campus_meta)

print("\n=== 2. BUILDING_META (MUESTRA Y CONTEO) ===")
building_meta = pd.read_csv('building_meta.csv')
print("Columnas:", building_meta.columns.tolist())
print(building_meta.head(10))
print("\nCantidad de edificios por campus_id:")
print(building_meta['campus_id'].value_counts())

print("\n=== 3. BUILDING_CONSUMPTION (MUESTRA) ===")
cons_sample = pd.read_csv('building_consumption.csv', nrows=5)
print("Columnas:", cons_sample.columns.tolist())
print(cons_sample)

print("\n=== 4. WEATHER_DATA (MUESTRA) ===")
weather_sample = pd.read_csv('weather_data.csv', nrows=5)
print("Columnas:", weather_sample.columns.tolist())
print(weather_sample)

print("\n=== 5. CALENDER (MUESTRA) ===")
cal_sample = pd.read_csv('calender.csv', nrows=5)
print("Columnas:", cal_sample.columns.tolist())
print(cal_sample)