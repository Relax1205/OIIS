# -*- coding: utf-8 -*-
# ИИС. Занятие 6. Запуск из каталога seminar/code.

# Блок 1. Подключение библиотек
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Блок 2. Чтение исходной таблицы
data_path = Path("flats.csv")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)
df = pd.read_csv(data_path)
print(df.head().to_string(index=False))

# Блок 3. Проверка данных
features = ["area", "floor", "center"]
required = features + ["price"]
assert df[required].notna().all().all()
assert df["center"].isin([0, 1]).all()
assert (df[["area", "price"]] > 0).all().all()
print(df[required].describe().round(2).to_string())

# Блок 4. График исходных наблюдений
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(df["area"], df["price"], alpha=0.75)
ax.set(xlabel="Площадь, м²", ylabel="Цена, у. е.")
fig.tight_layout()
fig.savefig(output_dir / "area_price.png", dpi=160)
plt.show()

# Блок 5. Разделение наблюдений
X = df[features]
y = df["price"]
split = train_test_split(X, y, test_size=0.3, random_state=42)
X_train, X_test, y_train, y_test = split
print("Обучение:", len(X_train), "Контроль:", len(X_test))

# Блок 6. Постоянный прогноз
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_prediction = baseline.predict(X_test)

# Блок 7. Обучение линейной регрессии
model = LinearRegression()
model.fit(X_train, y_train)
prediction = model.predict(X_test)

# Блок 8. Таблица показателей качества
baseline_mae = mean_absolute_error(y_test, baseline_prediction)
model_mae = mean_absolute_error(y_test, prediction)
baseline_r2 = r2_score(y_test, baseline_prediction)
model_r2 = r2_score(y_test, prediction)
metrics = pd.DataFrame({"MAE": [baseline_mae, model_mae], "R2": [baseline_r2, model_r2]})
metrics.index = ["Среднее обучения", "Линейная регрессия"]
print(metrics.round(3).to_string())

# Блок 9. Коэффициенты и их единицы
coefficients = pd.Series(model.coef_, index=features, name="coefficient")
print(coefficients.round(2).to_string())
print("Свободный член:", round(model.intercept_, 2))

# Блок 10. Таблица контрольных ошибок
result = X_test.copy()
result["actual"] = y_test
result["prediction"] = prediction
result["residual"] = result["actual"] - result["prediction"]
result["absolute_error"] = result["residual"].abs()
largest = result.sort_values("absolute_error", ascending=False).head(5)
print(largest.round(2).to_string())

# Блок 11. Фактическая и предсказанная цена
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(result["actual"], result["prediction"], alpha=0.8)
bounds = [result[["actual", "prediction"]].min().min(), result[["actual", "prediction"]].max().max()]
ax.plot(bounds, bounds, color="black", linestyle="--")
ax.set(xlabel="Фактическая цена, у. е.", ylabel="Прогноз, у. е.")
ax.set_xlim(bounds)
ax.set_ylim(bounds)
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
fig.savefig(output_dir / "actual_prediction.png", dpi=160)
plt.show()

# Блок 12. Остатки относительно прогноза
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(result["prediction"], result["residual"], alpha=0.8)
ax.axhline(0, color="black", linestyle="--")
ax.set(xlabel="Прогноз, у. е.", ylabel="Остаток: факт − прогноз, у. е.")
fig.tight_layout()
fig.savefig(output_dir / "residuals.png", dpi=160)
plt.show()

# Блок 13. Новый объект и сохранение результатов
new_flat = pd.DataFrame([[55.0, 5, 0]], columns=features)
new_prediction = model.predict(new_flat)[0]
print("Новый прогноз, у. е.:", round(new_prediction, 2))
metrics.to_csv(output_dir / "metrics.csv", encoding="utf-8-sig")
result.to_csv(output_dir / "predictions.csv", index_label="source_row")

