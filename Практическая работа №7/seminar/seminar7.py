# Блок 1. Подключение библиотек
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Блок 2. Чтение исходной таблицы
data_path = Path("customers.csv")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)
df = pd.read_csv(data_path)
features = ["visits", "spend"]
print(df.head().to_string(index=False))

# Блок 3. Проверка значений
assert df[features].notna().all().all()
assert np.isfinite(df[features].to_numpy()).all()
assert (df[features] > 0).all().all()
print(df[features].agg(["count", "mean", "min", "max"]).round(2).to_string())

# Блок 4. Диаграмма исходных наблюдений
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(df["visits"], df["spend"], alpha=0.8)
ax.set(xlabel="Посещаемость, усл. ед.", ylabel="Расходы, у. е.")
fig.tight_layout()
fig.savefig(output_dir / "customers.png", dpi=160)
plt.show()

# Блок 5. Стандартизация
scaler = StandardScaler()
X = scaler.fit_transform(df[features])
print("Средние:", scaler.mean_)
print("Масштабы:", scaler.scale_)

# Блок 6. Сравнение числа групп
rows = []
for k in range(1, 8):
    candidate = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rows.append({"k": k, "J": candidate.inertia_})
comparison = pd.DataFrame(rows)
print(comparison.round(3).to_string(index=False))

# Блок 7. График суммы квадратов
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(comparison["k"], comparison["J"], "o-")
ax.set(xlabel="Число групп k", ylabel="Сумма квадратов J")
fig.tight_layout()
fig.savefig(output_dir / "criterion.png", dpi=160)
plt.show()

# Блок 8. Итоговая модель
model = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = model.fit_predict(X)
result = df.copy()
result["cluster"] = labels

# Блок 9. Численность и средние признаки
groups = result.groupby("cluster")
summary = groups[features].mean()
summary.insert(0, "count", groups.size())
print(summary.round(2).to_string())

# Блок 10. Центры в исходных единицах
original_centers = scaler.inverse_transform(model.cluster_centers_)
centers = pd.DataFrame(original_centers, columns=features)
centers.index.name = "cluster"
print(centers.round(2).to_string())

# Блок 11. Диаграмма групп
fig, ax = plt.subplots(figsize=(7, 4))
for cluster in centers.index:
    part = result[result["cluster"] == cluster]
    ax.scatter(part["visits"], part["spend"], label=f"Группа {cluster}")
ax.scatter(
    centers["visits"], centers["spend"], marker="X", s=160, c="black", label="Центры"
)
ax.set(xlabel="Посещаемость, усл. ед.", ylabel="Расходы, у. е.")
ax.legend()
fig.tight_layout()
fig.savefig(output_dir / "clusters.png", dpi=160)
plt.show()

# Блок 12. Новый покупатель
new_customer = pd.DataFrame([[2.0, 750.0]], columns=features)
new_X = scaler.transform(new_customer)
new_label = model.predict(new_X)[0]
print("Номер группы нового покупателя:", new_label)

# Блок 13. Сохранение таблиц
comparison.to_csv(output_dir / "criterion.csv", index=False)
result.to_csv(output_dir / "customers_clusters.csv", index_label="source_row")
summary.to_csv(output_dir / "summary.csv")
centers.to_csv(output_dir / "centers.csv")
