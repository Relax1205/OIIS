"""Семинар 3. Последовательная обработка данных клиентов.
Запуск: python seminar3_live.py
Данные читаются из папки скрипта, результаты пишутся в results/.
"""


# Блок 01. Рабочая папка и параметры
from pathlib import Path
import hashlib
import json
import platform
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = BASE / "clients.csv"
OUTPUT = BASE / "results"
AGE_MIN, AGE_MAX = 0, 100
assert DATA.is_file(), f"Файл не найден: {DATA}"
print("Python:", platform.python_version(), "pandas:", pd.__version__)


# Блок 02. Загрузка и проверка схемы
raw = pd.read_csv(DATA, encoding="utf-8")
required = {"client_id", "age", "city", "spend", "premium"}
missing_columns = required - set(raw.columns)
extra_columns = set(raw.columns) - required
assert not missing_columns, f"Нет полей: {missing_columns}"
assert not extra_columns, f"Неожиданные поля: {extra_columns}"
print("Строк и столбцов:", raw.shape)
print(raw.head().to_string(index=False))


# Блок 03. Структура и первичные статистики
raw.info()
print(raw.describe(include="all").to_string())
print("Уникальных идентификаторов:", raw["client_id"].nunique())
print("Исходные варианты города:")
print(raw["city"].value_counts(dropna=False).to_string())


# Блок 04. Функция отчёта о качестве
def quality_profile(frame):
    return pd.DataFrame({
        "тип": frame.dtypes.astype(str),
        "пропуски": frame.isna().sum(),
        "доля_пропусков": frame.isna().mean(),
        "различных_значений": frame.nunique(dropna=True),
    })

quality_before = quality_profile(raw)
print(quality_before.to_string())


# Блок 05. Числовые поля и ошибки преобразования
typed = raw.copy(deep=True)
parse_errors = {}
for column in ["client_id", "age", "spend", "premium"]:
    numeric = pd.to_numeric(typed[column], errors="coerce")
    parse_errors[column] = int((typed[column].notna() & numeric.isna()).sum())
    typed[column] = numeric
assert typed["client_id"].notna().all()
assert typed["client_id"].mod(1).eq(0).all()
typed["client_id"] = typed["client_id"].astype("int64")
assert typed["spend"].notna().all() and typed["spend"].ge(0).all()
assert typed["premium"].isin([0, 1]).all()
print("Ошибки числового чтения:", parse_errors)


# Блок 06. Нормализация названий городов
normalized = typed.copy(deep=True)
normalized["city"] = (
    normalized["city"].astype("string").str.strip().str.title().replace("", pd.NA)
)
city_audit = pd.DataFrame({
    "исходное": raw["city"], "нормализованное": normalized["city"]
}).drop_duplicates()
print(city_audit.to_string(index=False))
print(normalized["city"].value_counts(dropna=False).to_string())


# Блок 07. Контроль дубликатов и ключа
print("Полных повторов:", int(normalized.duplicated().sum()))
conflicts = normalized.loc[normalized["client_id"].duplicated(keep=False)]
assert conflicts.empty, "Повтор ключа требует проверки источника"

duplicate_demo = pd.concat([normalized, normalized.iloc[[0]]], ignore_index=True)
deduplicated_demo = duplicate_demo.drop_duplicates()
print("Учебная копия:", len(duplicate_demo), "после удаления:", len(deduplicated_demo))
assert len(deduplicated_demo) == len(normalized)


# Блок 08. Проверка возраста и признаки качества
validated = normalized.copy(deep=True)
validated["age_missing_source"] = raw["age"].isna()
outside = validated["age"].notna() & ~validated["age"].between(AGE_MIN, AGE_MAX)
validated["age_invalid"] = outside
validated.loc[outside, "age"] = float("nan")
validated["age_to_fill"] = validated["age"].isna()
print("Исходные пропуски:", int(validated["age_missing_source"].sum()))
print("Нарушение диапазона:", int(outside.sum()))
print("Возраст для обработки:", int(validated["age_to_fill"].sum()))


# Блок 09. Квартили и статистическая диагностика
q1, q3 = normalized["age"].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
iqr_candidates = normalized.loc[
    normalized["age"].notna() & ~normalized["age"].between(lower, upper),
    ["client_id", "age"],
]
print("Q1, Q3, IQR:", q1, q3, iqr)
print("Границы IQR:", lower, upper)
print(iqr_candidates.to_string(index=False))


# Блок 10. Удаление строк без допустимого возраста
drop_clean = validated.dropna(subset=["age"]).copy()
rows_removed = len(validated) - len(drop_clean)
print("Осталось:", len(drop_clean))
print("Удалено:", rows_removed, "доля:", rows_removed / len(validated))
print("Группы до удаления:")
print(validated["city"].value_counts(dropna=False).to_string())
print("Группы после удаления:")
print(drop_clean["city"].value_counts(dropna=False).to_string())


# Блок 11. Заполнение общей медианой
median_age = float(validated["age"].median())
assert pd.notna(median_age), "Нет допустимого возраста для медианы"
median_clean = validated.copy()
median_clean["age"] = median_clean["age"].fillna(median_age)
assert median_clean["age"].notna().all()
assert len(median_clean) == len(raw)
print("Медиана для заполнения:", median_age)
print("Заполнено:", int(validated["age"].isna().sum()))


# Блок 12. Групповые медианы и запасное значение
group_medians = validated.groupby("city")["age"].median()
group_clean = validated.copy()
replacement = group_clean["city"].map(group_medians)
group_clean["age"] = group_clean["age"].fillna(replacement).fillna(median_age)
assert group_clean["age"].notna().all()
print("Медианы по городам:")
print(group_medians.to_string())
print("Общая медиана для отсутствующей группы:", median_age)


# Блок 13. Сравнение трёх вариантов обработки
variants = {
    "удаление": drop_clean,
    "общая медиана": median_clean,
    "медиана группы": group_clean,
}
comparison = pd.DataFrame([
    {"способ": name, "строк": len(frame), "средний_возраст": frame["age"].mean(),
     "медиана_возраста": frame["age"].median(), "средние_расходы": frame["spend"].mean()}
    for name, frame in variants.items()
])
print(comparison.round(2).to_string(index=False))
clean = median_clean.copy()


# Блок 14. Фильтрация и проверка выбранных записей
threshold = 12000
selected = clean.loc[
    clean["spend"].gt(threshold) & clean["premium"].eq(1),
    ["client_id", "city", "age", "spend"],
].sort_values("spend", ascending=False)
print("Расходы выше порога:", int(clean["spend"].gt(threshold).sum()))
print("Выше порога и premium=1:", len(selected))
print(selected.head(10).to_string(index=False))


# Блок 15. Группировка с числом наблюдений
def city_summary(frame):
    grouped = frame.assign(city_label=frame["city"].fillna("Не указан"))
    return grouped.groupby("city_label").agg(
        clients=("client_id", "size"),
        mean_spend=("spend", "mean"),
        median_spend=("spend", "median"),
        total_spend=("spend", "sum"),
    ).sort_values("mean_spend")

summary = city_summary(clean)
assert int(summary["clients"].sum()) == len(clean)
print(summary.round(2).to_string())


# Блок 16. Соединение с учебным справочником
city_reference = pd.DataFrame({
    "city": ["Казань", "Москва", "Новосибирск"],
    "city_code": ["C01", "C02", "C03"],
})
enriched = clean.merge(
    city_reference, on="city", how="left", validate="many_to_one", indicator=True
)
assert len(enriched) == len(clean)
assert enriched["client_id"].is_unique
print(enriched["_merge"].value_counts().to_string())
unmatched = enriched.loc[
    enriched["_merge"].eq("left_only"), ["client_id", "city"]
]
print(unmatched.to_string(index=False))


# Блок 17. Распределение возраста до и после проверки
age_fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, frame, title in zip(
    axes, [normalized, validated], ["До проверки диапазона", "Допустимые значения"]
):
    ax.hist(frame["age"].dropna(), bins=12, color="#277c86", edgecolor="white")
    ax.set(title=title, xlabel="Возраст, лет", ylabel="Число клиентов")
age_fig.tight_layout()
plt.show()


# Блок 18. Влияние обработки на средние расходы
spend_compare = pd.concat(
    {name: city_summary(frame)["mean_spend"] for name, frame in variants.items()},
    axis=1,
)
spend_fig, ax = plt.subplots(figsize=(10, 4.5))
spend_compare.plot.barh(ax=ax, color=["#233b59", "#277c86", "#c18a42"])
ax.set(xlabel="Средние расходы (единицы исходного файла)", ylabel="Город")
ax.set_title("Состав строк и средние расходы по городам")
spend_fig.tight_layout()
plt.show()
print(spend_compare.round(2).to_string())


# Блок 19. Разделение перед вычислением параметров
train = validated.sample(frac=0.75, random_state=42).copy()
test = validated.drop(index=train.index).copy()
assert set(train["client_id"]).isdisjoint(set(test["client_id"]))
assert len(train) + len(test) == len(validated)
print("Обучение:", len(train), "проверка:", len(test))
print("Это демонстрация подготовки, модель здесь не обучается.")


# Блок 20. Заполнение по обучающей части
train_median = float(train["age"].median())
assert pd.notna(train_median)
train_ready, test_ready = train.copy(), test.copy()
for frame in [train_ready, test_ready]:
    frame["age"] = frame["age"].fillna(train_median)
    frame["city"] = frame["city"].fillna("Не указан")
print("Сохранённая обучающая медиана:", train_median)
print("Пропуски возраста:", train_ready["age"].isna().sum(), test_ready["age"].isna().sum())


# Блок 21. Единый состав индикаторных признаков
city_train = pd.get_dummies(train_ready["city"], prefix="city", dtype=int)
city_test_raw = pd.get_dummies(test_ready["city"], prefix="city", dtype=int)
city_test = city_test_raw.reindex(columns=city_train.columns, fill_value=0)
unknown_cities = set(test_ready["city"]) - set(train_ready["city"])
assert city_train.columns.equals(city_test.columns)
print("Столбцы:", city_train.columns.tolist())
print("Новые города в проверке:", sorted(unknown_cities))


# Блок 22. Масштабирование и проверка матриц
numeric_columns = ["age", "spend"]
centers = train_ready[numeric_columns].mean()
scales = train_ready[numeric_columns].std(ddof=0).replace(0, 1)
train_scaled = (train_ready[numeric_columns] - centers) / scales
test_scaled = (test_ready[numeric_columns] - centers) / scales
X_train = pd.concat([train_scaled, city_train], axis=1)
X_test = pd.concat([test_scaled, city_test], axis=1)
assert X_train.columns.equals(X_test.columns)
assert X_train.notna().all().all() and X_test.notna().all().all()
print("Матрицы признаков:", X_train.shape, X_test.shape)
print("Средние обучающих числовых признаков:", train_scaled.mean().round(10).to_dict())


# Блок 23. Сохранение данных, параметров и отчёта
OUTPUT.mkdir(exist_ok=True)
clean.to_csv(OUTPUT / "clients_clean.csv", index=False, encoding="utf-8")
summary.to_csv(OUTPUT / "city_summary.csv", encoding="utf-8")
quality_before.to_csv(OUTPUT / "quality_before.csv", encoding="utf-8")
quality_profile(clean).to_csv(OUTPUT / "quality_after.csv", encoding="utf-8")
comparison.to_csv(OUTPUT / "strategy_comparison.csv", index=False, encoding="utf-8")
X_train.to_csv(OUTPUT / "X_train.csv", index=False)
X_test.to_csv(OUTPUT / "X_test.csv", index=False)
parameters = {
    "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    "pandas_version": pd.__version__, "rows_in": len(raw), "rows_out": len(clean),
    "descriptive_median": median_age, "train_median": train_median,
    "centers": centers.to_dict(), "scales": scales.to_dict(),
    "feature_columns": X_train.columns.tolist(),
}
parameter_text = json.dumps(parameters, ensure_ascii=False, indent=2)
(OUTPUT / "parameters.json").write_text(parameter_text, encoding="utf-8")
age_fig.savefig(OUTPUT / "age_distribution.png", dpi=160)
spend_fig.savefig(OUTPUT / "spend_comparison.png", dpi=160)
reloaded = pd.read_csv(OUTPUT / "clients_clean.csv")
assert len(reloaded) == len(clean) and reloaded["client_id"].is_unique
assert reloaded["age"].between(AGE_MIN, AGE_MAX).all()
print("Результаты сохранены:", OUTPUT)
