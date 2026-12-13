# Дополнительное задание: воспроизведение оценки в Orange

Дицель Никита Сергеевич, ИКБО-11-23, № зачётной книжки 22 (SEED = 22).

Цель: повторить в Orange итоговую оценку на **тех же** частях, что и в ноутбуке, и сравнить результат с Python. Orange не заменяет обязательный ноутбук. Выбор модели, зафиксированный в ноутбуке до проверки на test, не меняется.

## Файлы

| Файл | Содержание |
|---|---|
| `seminar4_orange.ows` | схема Orange; открывается в Orange 3.40 через File → Open |
| `orange_train.csv`, `orange_test.csv` | индивидуальные части из ноутбука: 105 и 45 объектов, 4 измерения и `species`; порядок строк совпадает с `results/test_predictions.csv` |
| `orange_scheme.png` | схема соединений |
| `orange_test_and_score.png` | Test & Score: режим проверки и метрики |
| `orange_confusion_matrix.png` | матрица ошибок дерева в Orange |
| `orange_tree_settings.png`, `orange_knn_settings.png`, `orange_preprocess_settings.png`, `orange_select_columns_train.png` | настройки виджетов |
| `orange_scores.csv` | метрики из Test & Score |

CSV-файлы лежат рядом с `.ows`. Пути в схеме относительные, поэтому папку `orange/` можно перенести целиком.

## Схема соединений

![Схема Orange](orange_scheme.png)

| Откуда (выход) | Куда (вход) |
|---|---|
| File (train 105) → Data | Select Columns (train) → Data |
| File (test 45) → Data | Select Columns (test) → Data |
| Select Columns (train) → Data | Test & Score → **Data** |
| Select Columns (test) → Data | Test & Score → **Test Data** |
| Tree (depth 3) → Learner | Test & Score → Learner |
| Preprocess (standardize) → Preprocessor | kNN (k=9) → Preprocessor |
| kNN (k=9) → Learner | Test & Score → Learner |
| Test & Score → Evaluation Results | Confusion Matrix → Evaluation Results |

## Настройки

- **Select Columns** (для обеих частей): признаки — `sepal_length`, `sepal_width`, `petal_length`, `petal_width`; целевая переменная — `species`. Без этого шага Orange читает CSV без целевой переменной.
- **Test & Score**: режим **Test on test data**. Модели обучаются только на входе Data (105 объектов), оцениваются только на входе Test Data (45 объектов). Cross validation и Test on train data не используются.
- **Tree**: Limit the maximal tree depth = **3** (лучшая глубина из `experiment.json`). Чтобы приблизиться к настройкам sklearn по умолчанию: Min. number of instances in leaves = 1, Do not split subsets smaller than = 2, Stop when majority reaches — выключено, Induce binary tree — включено.
- **kNN**: Number of neighbors = **9** (из `experiment.json`), Metric = Euclidean, Weight = Uniform.
- **Preprocess** → вход Preprocessor у kNN: Normalize Features → Standardize to μ=0, σ²=1. Стандартизация входит в процедуру обучения kNN, поэтому её параметры вычисляются по обучающей части, а не по объединённой таблице train + test. Это аналог `Pipeline(StandardScaler, KNeighborsClassifier)`.

## Результаты и сравнение с Python

| Модель | Python: test accuracy | Python: macro F1 | Python: ошибок | Orange: CA | Orange: F1 | Orange: ошибок |
|---|---|---|---|---|---|---|
| **Дерево, глубина 3** (основная модель) | 0.9333 | 0.9333 | 3 | 0.8889 | 0.8912 | 5 |
| kNN, k = 9, со стандартизацией | 0.9556 | 0.9554 | 2 | 0.9556 | 0.9554 | 2 |

F1 в Test & Score — среднее по классам, взвешенное по их размеру. Классы в test сбалансированы (15/15/15), поэтому оно совпадает с macro F1 из ноутбука.

**kNN** воспроизведён полностью: та же accuracy, тот же F1, те же 2 ошибки.

**Дерево** в Orange ошиблось на 2 объекта больше. Разбиение здесь ни при чём, отличается реализация алгоритма:

- Виджет Tree использует собственную реализацию Orange: критерий — прирост информации (энтропия), а порог разбиения ставится **на значение из обучающей выборки**. Первое разбиение — `petal_length ≤ 1.7`, где 1.7 — максимум setosa в train.
- `DecisionTreeClassifier` в sklearn использует критерий Джини и ставит порог **посередине** между соседними значениями: `petal_width ≤ 0.75`.
- В test есть два цветка setosa с длиной лепестка 1.9 см: `case_id` 45 и 25. В Orange они попадают в ветвь `> 1.7` и классифицируются как versicolor. Остальные 3 ошибки совпадают с Python: 120 и 134 (virginica → versicolor), 71 (versicolor → virginica).
- Контрольная проверка: если в Orange взять обёртку над sklearn (`Orange.classification.SklTreeLearner(max_depth=3)`) и тот же `TestOnTestData`, получаются accuracy 0.9333 и 3 ошибки, как в ноутбуке.

## Вывод

На тех же частях (105/45) Orange полностью воспроизвёл результат kNN. Для дерева расхождение объясняется реализацией алгоритма: критерий разбиения и правило выбора порога. Это соответствует предупреждению в инструкции, что реализации алгоритмов могут различаться. Основная модель остаётся той, что выбрана в ноутбуке по внутренней CV до обращения к test: дерево глубины 3. Результаты на test, в том числе полученные в Orange, для смены выбора не используются.
