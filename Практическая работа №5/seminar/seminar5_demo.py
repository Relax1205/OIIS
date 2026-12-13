# Блок 01. Библиотеки и параметры
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)
SEED = 17
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
NAMES = ["setosa", "versicolor", "virginica"]
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 160, "font.size": 14, "axes.titlesize": 16})

# Блок 02. Загрузка и контроль данных
iris = load_iris()
X = np.asarray(iris.data, dtype=float)
y = np.asarray(iris.target, dtype=int)
ids = np.arange(len(y))
assert X.shape == (150, 4)
assert np.isfinite(X).all()
assert np.array_equal(np.unique(y), np.arange(3))
frame = pd.DataFrame(X, columns=FEATURES)
frame["target"] = y
frame.to_csv(BASE / "iris.csv", index=False)
print(frame.groupby("target").size())

# Блок 03. Отделение тестовой выборки
train_ids, test_ids = train_test_split(ids, test_size=0.30, random_state=SEED, stratify=y)
Xtr, Xte = X[train_ids], X[test_ids]
ytr, yte = y[train_ids], y[test_ids]
assert len(np.intersect1d(train_ids, test_ids)) == 0
assert len(train_ids) + len(test_ids) == len(ids)
print("train:", len(ytr), "test:", len(yte))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(Xtr, ytr))

# Блок 04. Изображение обучающих наблюдений
fig, ax = plt.subplots(figsize=(7, 4))
for c, label in enumerate(NAMES):
    mask = ytr == c
    ax.scatter(Xtr[mask, 2], Xtr[mask, 3], label=label, s=32)
ax.set(xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "train_scatter.png")
plt.show()

# Блок 05. Конвейер ближайших соседей
knn = Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))])
knn.fit(Xtr, ytr)
scale = knn.named_steps["scale"]
Ztr = scale.transform(Xtr)
print(pd.DataFrame({"mean": scale.mean_, "scale": scale.scale_}, index=FEATURES))
assert np.allclose(Ztr.mean(axis=0), 0, atol=1e-12)

# Блок 06. Ручной поиск соседей
query = Xtr[0:1]
zquery = scale.transform(query)
distances = np.linalg.norm(Ztr - zquery[0], axis=1)
neighbors = np.argsort(distances)[1:6]
votes = np.bincount(ytr[neighbors], minlength=3)
manual_class = int(np.argmax(votes))
neighbor_table = pd.DataFrame({"row_id": train_ids[neighbors], "distance": distances[neighbors], "class": ytr[neighbors]})
neighbor_table.to_csv(OUT / "neighbors.csv", index=False)
print(neighbor_table, "votes:", votes, "class:", manual_class)

# Блок 07. Проверка влияния масштаба
rows = []
for factor in [1.0, 100.0]:
    altered = Xtr.copy()
    altered[:, 0] *= factor
    for scaled in [False, True]:
        candidate = Pipeline([("scale", StandardScaler() if scaled else "passthrough"), ("model", KNeighborsClassifier(5))])
        scores = cross_validate(candidate, altered, ytr, cv=folds, scoring="accuracy")
        rows.append({"factor": factor, "scaled": scaled, "cv_mean": scores["test_score"].mean()})
scale_effect = pd.DataFrame(rows)
scale_effect.to_csv(OUT / "scale_effect.csv", index=False)
print(scale_effect)

# Блок 08. Поиск числа соседей и весов
knn_grid = {"model__n_neighbors": [1, 3, 5, 9, 15, 25], "model__weights": ["uniform", "distance"]}
knn_search = GridSearchCV(knn, knn_grid, cv=folds, scoring="accuracy", return_train_score=True, n_jobs=1)
knn_search.fit(Xtr, ytr)
knn_cv = pd.DataFrame(knn_search.cv_results_)
knn_cv.to_csv(OUT / "knn_cv.csv", index=False)
print(knn_search.best_params_, knn_search.best_score_)

# Блок 09. График внутренней проверки k-NN
fig, ax = plt.subplots(figsize=(7, 4))
for weights in ["uniform", "distance"]:
    part = knn_cv[knn_cv["param_model__weights"] == weights].sort_values("param_model__n_neighbors")
    ax.errorbar(part["param_model__n_neighbors"].astype(int), part["mean_test_score"], yerr=part["std_test_score"], marker="o", label=weights)
ax.set(xlabel="Число соседей k", ylabel="Внутренняя accuracy", ylim=(0.65, 1.02))
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "knn_validation.png")
plt.show()

# Блок 10. Границы k-NN в двух измерениях
X2 = Xtr[:, 2:4]
u = np.linspace(X2[:, 0].min() - 0.4, X2[:, 0].max() + 0.4, 140)
v = np.linspace(X2[:, 1].min() - 0.3, X2[:, 1].max() + 0.3, 100)
xx, yy = np.meshgrid(u, v)
mesh = np.column_stack([xx.ravel(), yy.ravel()])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, sharey=True)
for ax, k in zip(axes, [1, 5, 25]):
    visual = Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(k))]).fit(X2, ytr)
    regions = visual.predict(mesh).reshape(xx.shape)
    ax.contourf(xx, yy, regions, levels=[-0.5, 0.5, 1.5, 2.5], cmap="Pastel1", alpha=0.7)
    ax.scatter(X2[:, 0], X2[:, 1], c=ytr, cmap="viridis", s=16, edgecolors="black", linewidths=0.3)
    ax.set(title=f"k = {k}", xlabel="Длина лепестка, см")
axes[0].set_ylabel("Ширина лепестка, см")
fig.tight_layout()
fig.savefig(OUT / "knn_regions.png")
plt.show()

# Блок 11. Вычисление критерия Джини
def gini(labels):
    counts = np.bincount(labels, minlength=3)
    proportions = counts / counts.sum()
    return float(1 - np.sum(proportions ** 2))
threshold = 2.45
left = Xtr[:, 2] <= threshold
parent_gini = gini(ytr)
child_gini = left.mean() * gini(ytr[left]) + (~left).mean() * gini(ytr[~left])
print("parent", parent_gini, "children", child_gini, "gain", parent_gini - child_gini)

# Блок 12. Обучение короткого дерева
short_tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=SEED)
short_tree.fit(Xtr, ytr)
print("depth", short_tree.get_depth(), "leaves", short_tree.get_n_leaves())
rules = export_text(short_tree, feature_names=FEATURES)
(OUT / "short_tree_rules.txt").write_text(rules, encoding="utf-8")
print(rules)

# Блок 13. Изображение структуры дерева
fig, ax = plt.subplots(figsize=(8, 6))
plot_tree(short_tree, feature_names=FEATURES, class_names=NAMES, filled=True, rounded=True, ax=ax, fontsize=18)
fig.tight_layout()
fig.savefig(OUT / "short_tree.png")
plt.show()

# Блок 14. Поиск параметров дерева
tree = DecisionTreeClassifier(random_state=SEED)
tree_grid = {"max_depth": [1, 2, 3, 5, None], "min_samples_leaf": [1, 3, 5]}
tree_search = GridSearchCV(tree, tree_grid, cv=folds, scoring="accuracy", return_train_score=True, n_jobs=1)
tree_search.fit(Xtr, ytr)
tree_cv = pd.DataFrame(tree_search.cv_results_)
tree_cv.to_csv(OUT / "tree_cv.csv", index=False)
print(tree_search.best_params_, tree_search.best_score_)

# Блок 15. Глубина и признаки переобучения
part = tree_cv[tree_cv["param_min_samples_leaf"] == 1].copy()
part["depth_axis"] = part["param_max_depth"].apply(lambda value: 8 if value is None else int(value))
part = part.sort_values("depth_axis")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(part["depth_axis"], part["mean_train_score"], "o-", label="Обучение внутри блоков")
ax.errorbar(part["depth_axis"], part["mean_test_score"], yerr=part["std_test_score"], marker="s", label="Внутренняя проверка")
ax.set(xlabel="Максимальная глубина", ylabel="Accuracy", ylim=(0.65, 1.02))
ax.set_xticks([1, 2, 3, 5, 8], ["1", "2", "3", "5", "без ограничения"])
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "tree_validation.png")
plt.show()

# Блок 16. Прямоугольные области дерева
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, sharey=True)
for ax, depth in zip(axes, [1, 3, None]):
    visual = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(X2, ytr)
    regions = visual.predict(mesh).reshape(xx.shape)
    ax.contourf(xx, yy, regions, levels=[-0.5, 0.5, 1.5, 2.5], cmap="Pastel1", alpha=0.7)
    ax.scatter(X2[:, 0], X2[:, 1], c=ytr, cmap="viridis", s=16, edgecolors="black", linewidths=0.3)
    ax.set(title=f"Глубина: {depth if depth is not None else 'без ограничения'}", xlabel="Длина лепестка, см")
axes[0].set_ylabel("Ширина лепестка, см")
fig.tight_layout()
fig.savefig(OUT / "tree_regions.png")
plt.show()

# Блок 17. Фиксация моделей перед тестом
models = {"knn": knn_search.best_estimator_, "tree": tree_search.best_estimator_}
selected = "knn" if knn_search.best_score_ >= tree_search.best_score_ else "tree"
selection = {"seed": SEED, "test_size": 0.30, "primary_model": selected, "knn_params": knn_search.best_params_, "tree_params": tree_search.best_params_}
(OUT / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
print("Основная модель по внутренней проверке:", selected)

# Блок 18. Заключительная оценка
predictions = {name: model.predict(Xte) for name, model in models.items()}
metric_rows = []
for name, model in models.items():
    train_prediction = model.predict(Xtr)
    metric_rows.append({"model": name, "train_accuracy": accuracy_score(ytr, train_prediction), "test_accuracy": accuracy_score(yte, predictions[name]), "test_macro_f1": f1_score(yte, predictions[name], average="macro"), "errors": int(np.sum(yte != predictions[name]))})
metrics = pd.DataFrame(metric_rows)
metrics.to_csv(OUT / "metrics.csv", index=False)
print(metrics.to_string(index=False))

# Блок 19. Матрицы ошибок и таблица предсказаний
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, name in zip(axes, models):
    cm = confusion_matrix(yte, predictions[name], labels=[0, 1, 2])
    ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title(name)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrices.png")
plt.show()
report = pd.DataFrame({"row_id": test_ids, "true_class": yte, "knn_class": predictions["knn"], "tree_class": predictions["tree"]})
report.to_csv(OUT / "test_predictions.csv", index=False)
print(report[(report.true_class != report.knn_class) | (report.true_class != report.tree_class)])

# Блок 20. Вероятности и путь нового объекта
new_object = np.array([[5.8, 2.7, 4.1, 1.0]])
for name, model in models.items():
    print(name, "class", model.predict(new_object), "probabilities", model.predict_proba(new_object))
final_tree = models["tree"]
path = final_tree.decision_path(new_object).indices
leaf_id = int(final_tree.apply(new_object)[0])
print("Узлы пути:", path, "лист:", leaf_id)
assert leaf_id in path
assert np.allclose(models["knn"].predict_proba(new_object).sum(axis=1), 1)
assert np.allclose(final_tree.predict_proba(new_object).sum(axis=1), 1)

# Блок 21. Сохранение итогового эксперимента
split = pd.DataFrame({"row_id": ids, "part": np.where(np.isin(ids, train_ids), "train", "test")})
split.to_csv(OUT / "split.csv", index=False)
final_rules = export_text(final_tree, feature_names=FEATURES)
(OUT / "final_tree_rules.txt").write_text(final_rules, encoding="utf-8")
fig, ax = plt.subplots(figsize=(8, 6))
plot_tree(final_tree, feature_names=FEATURES, class_names=NAMES, filled=True, rounded=True, ax=ax, fontsize=18)
fig.tight_layout()
fig.savefig(OUT / "final_tree.png")
plt.show()
print("Результаты сохранены:", OUT)
