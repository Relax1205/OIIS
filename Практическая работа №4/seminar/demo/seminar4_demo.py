from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUTPUT = BASE / "results"
OUTPUT.mkdir(exist_ok=True)
SEED, TEST_SIZE = 42, 0.25
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

raw = pd.read_csv(BASE / "iris.csv")
X = raw[FEATURES].copy()
y = raw["target"].copy()
print(raw.head().to_string(index=False))
print("Размер X:", X.shape, "Размер y:", y.shape)

assert len(raw) == 150
assert raw["case_id"].is_unique
assert not raw[FEATURES + ["target"]].isna().any().any()
assert np.isfinite(X.to_numpy()).all()
assert X.gt(0).all().all()
assert set(y.unique()) == {0, 1, 2}
print("Пропуски:", int(raw.isna().sum().sum()))
print("Число объектов каждого класса:")
print(y.value_counts().sort_index().to_string())

print(X.describe().round(2).to_string())
print("Идентификатор case_id исключён из признаков.")
print("Все четыре измерения заданы в сантиметрах.")

train_idx, test_idx = train_test_split(
    raw.index, test_size=TEST_SIZE, random_state=SEED, stratify=y
)
X_train, X_test = X.loc[train_idx], X.loc[test_idx]
y_train, y_test = y.loc[train_idx], y.loc[test_idx]
assert set(train_idx).isdisjoint(set(test_idx))
assert len(train_idx) + len(test_idx) == len(raw)
print("Обучение:", X_train.shape, "Тест:", X_test.shape)

class_counts = pd.DataFrame({
    "all": y.value_counts().sort_index(),
    "train": y_train.value_counts().sort_index(),
    "test": y_test.value_counts().sort_index(),
})
class_counts.index = CLASS_NAMES
print(class_counts.to_string())

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, name in enumerate(CLASS_NAMES):
    part = X_train.loc[y_train.eq(label)]
    ax.scatter(part["petal_length"], part["petal_width"], label=name, alpha=0.8)
ax.set(xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см")
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT / "train_scatter.png", dpi=160)
plt.show()

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
base_train = baseline.predict(X_train)
print("Базовая accuracy на train:", accuracy_score(y_train, base_train))

tree = DecisionTreeClassifier(max_depth=3, random_state=SEED)
tree.fit(X_train, y_train)
print("Фактическая глубина:", tree.get_depth())
print("Количество листьев:", tree.get_n_leaves())
print("Accuracy train:", accuracy_score(y_train, tree.predict(X_train)))

train_prediction = tree.predict(X_train)
train_preview = pd.DataFrame({
    "case_id": raw.loc[train_idx, "case_id"],
    "actual": y_train,
    "predicted": train_prediction,
})
print(train_preview.head(8).to_string(index=False))
print("Ошибок train:", int((train_prediction != y_train.to_numpy()).sum()))

train_depth_rows = []
for depth in [1, 2, 3, 4, None]:
    candidate = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
    candidate.fit(X_train, y_train)
    train_depth_rows.append({
        "depth": str(depth), "leaves": candidate.get_n_leaves(),
        "train_accuracy": accuracy_score(y_train, candidate.predict(X_train)),
    })
train_depth_table = pd.DataFrame(train_depth_rows)
print(train_depth_table.to_string(index=False))

knn = Pipeline([
    ("scale", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5)),
])
knn.fit(X_train, y_train)
print("Accuracy kNN train:", accuracy_score(y_train, knn.predict(X_train)))

scaler = knn.named_steps["scale"]
scale_table = pd.DataFrame({
    "feature": FEATURES, "mean_train": scaler.mean_, "scale_train": scaler.scale_,
})
print(scale_table.round(4).to_string(index=False))
assert scaler.n_samples_seen_ == len(X_train)

cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
fold_rows = []
for fold, (fit_idx, valid_idx) in enumerate(cv.split(X_train, y_train), start=1):
    fold_rows.append({"fold": fold, "fit": len(fit_idx), "validation": len(valid_idx)})
    assert set(fit_idx).isdisjoint(set(valid_idx))
print(pd.DataFrame(fold_rows).to_string(index=False))

tree_search = GridSearchCV(
    DecisionTreeClassifier(random_state=SEED),
    {"max_depth": [1, 2, 3, 4, None]},
    scoring="accuracy", cv=cv, return_train_score=True, n_jobs=1,
)
tree_search.fit(X_train, y_train)
tree_cv = pd.DataFrame(tree_search.cv_results_)[[
    "param_max_depth", "mean_train_score", "mean_test_score", "std_test_score"
]]
print(tree_cv.to_string(index=False))
print("Лучшая глубина:", tree_search.best_params_)

knn_search = GridSearchCV(
    knn, {"model__n_neighbors": [3, 5, 7, 9]},
    scoring="accuracy", cv=cv, return_train_score=True, n_jobs=1,
)
knn_search.fit(X_train, y_train)
knn_cv = pd.DataFrame(knn_search.cv_results_)[[
    "param_model__n_neighbors", "mean_train_score", "mean_test_score", "std_test_score"
]]
print(knn_cv.to_string(index=False))
print("Лучшее число соседей:", knn_search.best_params_)

cv_comparison = pd.DataFrame([
    {"model": "tree", "cv_accuracy": tree_search.best_score_},
    {"model": "knn", "cv_accuracy": knn_search.best_score_},
])
selected_name = cv_comparison.sort_values(
    "cv_accuracy", ascending=False, kind="stable"
).iloc[0]["model"]
print(cv_comparison.to_string(index=False))
print("Модель выбрана до оценки на test:", selected_name)

models = {
    "baseline": baseline,
    "tree": tree_search.best_estimator_,
    "knn": knn_search.best_estimator_,
}
selected_model = models[selected_name]
print("Выбранный объект:", selected_model)
print("Лучшие модели автоматически переобучены на всей train-части.")

predictions = {name: model.predict(X_test) for name, model in models.items()}
metric_rows = []
for name, model in models.items():
    pred = predictions[name]
    metric_rows.append({
        "model": name,
        "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
        "test_accuracy": accuracy_score(y_test, pred),
        "test_macro_f1": f1_score(y_test, pred, average="macro"),
        "test_errors": int((pred != y_test.to_numpy()).sum()),
    })
metrics = pd.DataFrame(metric_rows)
print(metrics.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, name in zip(axes, ["tree", "knn"]):
    matrix = confusion_matrix(y_test, predictions[name], labels=[0, 1, 2])
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=ax, colorbar=False, cmap="Blues", values_format="d"
    )
    ax.set(title=name, xlabel="Предсказанный класс", ylabel="Истинный класс")
fig.tight_layout()
fig.savefig(OUTPUT / "confusion_matrices.png", dpi=160)
plt.show()
print(classification_report(
    y_test, predictions[selected_name], labels=[0, 1, 2], target_names=CLASS_NAMES,
    digits=3, zero_division=0,
))

test_output = raw.loc[test_idx].copy()
test_output["predicted"] = predictions[selected_name]
test_output["correct"] = test_output["target"].eq(test_output["predicted"])
errors = test_output.loc[~test_output["correct"]]
print("Ошибки выбранной модели:")
print(errors.to_string(index=False))
print("Изменять параметры по этой таблице в данном эксперименте не будем.")

probabilities = selected_model.predict_proba(X_test)
assert np.allclose(probabilities.sum(axis=1), 1)
for column, class_code in enumerate(selected_model.classes_):
    test_output[f"p_{CLASS_NAMES[int(class_code)]}"] = probabilities[:, column]
print(test_output[["case_id", "target", "predicted"] + [
    f"p_{name}" for name in CLASS_NAMES
]].head().round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 6))
plot_tree(
    models["tree"], feature_names=FEATURES, class_names=CLASS_NAMES,
    filled=True, rounded=False, impurity=False, fontsize=9, ax=ax,
)
fig.tight_layout()
fig.savefig(OUTPUT / "selected_tree.png", dpi=160)
plt.show()

metrics.to_csv(OUTPUT / "metrics.csv", index=False)
cv_comparison.to_csv(OUTPUT / "cv_comparison.csv", index=False)
tree_cv.to_csv(OUTPUT / "tree_cv.csv", index=False)
knn_cv.to_csv(OUTPUT / "knn_cv.csv", index=False)
test_output.to_csv(OUTPUT / "test_predictions.csv", index=False)
for indices, name in [(train_idx, "orange_train"), (test_idx, "orange_test")]:
    exported = raw.loc[indices, FEATURES].copy()
    exported["species"] = y.loc[indices].map(dict(enumerate(CLASS_NAMES)))
    exported.to_csv(OUTPUT / f"{name}.csv", index=False)
manifest = {
    "seed": SEED, "test_size": TEST_SIZE, "features": FEATURES,
    "train_ids": raw.loc[train_idx, "case_id"].astype(int).tolist(),
    "test_ids": raw.loc[test_idx, "case_id"].astype(int).tolist(),
    "selected_model": selected_name,
    "tree_params": tree_search.best_params_, "knn_params": knn_search.best_params_,
    "sklearn_version": sklearn.__version__,
    "data_sha256": hashlib.sha256((BASE / "iris.csv").read_bytes()).hexdigest(),
}
(OUTPUT / "experiment.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("Отчёт сохранён в", OUTPUT)

new_sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=FEATURES)
new_class = int(selected_model.predict(new_sample)[0])
print("Предсказанный вид:", CLASS_NAMES[new_class])
print("Оценки вероятностей:", selected_model.predict_proba(new_sample).round(3))
print("Истинный вид нового объекта не задан: это демонстрация применения.")

saved_metrics = pd.read_csv(OUTPUT / "metrics.csv")
saved_predictions = pd.read_csv(OUTPUT / "test_predictions.csv")
assert len(saved_metrics) == 3
assert len(saved_predictions) == len(X_test)
assert len(set(manifest["train_ids"]) & set(manifest["test_ids"])) == 0
assert set(FEATURES) == set(new_sample.columns)
print("Проверено:", len(X_train), "обучающих и", len(X_test), "тестовых объектов.")
print("Файлы отчёта доступны для повторного выполнения и анализа.")
