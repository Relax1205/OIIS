import argparse
import csv
import gzip
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import MultinomialNB

from diagrams import draw_results


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "rureviews.csv.gz"
LABELS = ("отрицательный", "нейтральный", "положительный")
METHODS = ("Частоты", "TF–IDF")
WORD_PATTERN = r"(?u)\b[а-яё]+\b"


def read_reviews(path=DATA):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select_part(rows, part):
    return [row for row in rows if row["часть"] == part]


def build_vectorizer(method, ngram_range, min_df):
    options = dict(token_pattern=WORD_PATTERN, ngram_range=ngram_range, min_df=min_df)
    if method == METHODS[0]:
        return CountVectorizer(**options)
    if method == METHODS[1]:
        return TfidfVectorizer(**options, norm=None)
    raise ValueError(f"Неизвестное представление: {method}")


def classify(train, evaluation, method, *, ngram_range=(1, 1), min_df=3):
    vectorizer = build_vectorizer(method, ngram_range, min_df)
    train_matrix = vectorizer.fit_transform(row["текст"] for row in train)
    evaluation_matrix = vectorizer.transform(row["текст"] for row in evaluation)
    classifier = MultinomialNB(alpha=1.0)
    classifier.fit(train_matrix, [row["метка"] for row in train])
    predicted = classifier.predict(evaluation_matrix)
    return predicted, train_matrix.shape[1]


def measure(matrix):
    correct = matrix.diagonal()
    true = matrix.sum(axis=1)
    assigned = matrix.sum(axis=0)
    accuracy = correct.sum() / matrix.sum()
    precision = [n / total if total else None for n, total in zip(correct, assigned)]
    recall = [n / total if total else None for n, total in zip(correct, true)]
    return accuracy, precision, recall


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(columns)
        writer.writerows(rows)


def run(part="настройка", output=None):
    rows = read_reviews()
    train = select_part(rows, "обучение")
    evaluation = select_part(rows, part)
    true = [row["метка"] for row in evaluation]
    output = Path(output) if output is not None else HERE / "results" / part
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    predictions = {}
    for method in METHODS:
        predicted, size = classify(train, evaluation, method)
        matrix = confusion_matrix(true, predicted, labels=LABELS)
        results[method] = (matrix, *measure(matrix), size)
        predictions[method] = predicted

    write_table(output / "scores.csv", ("представление", "класс", "доля верных", "точность",
                                        "полнота", "число признаков"),
                ((method, label, accuracy, p, r, size)
                 for method, (_, accuracy, precision, recall, size) in results.items()
                 for label, p, r in zip(LABELS, precision, recall)))
    write_table(output / "predictions.csv", ("номер", "метка", *METHODS, "текст"),
                ((row["номер"], row["метка"], *guesses, row["текст"])
                 for row, guesses in zip(evaluation, zip(*predictions.values()))))
    draw_results(output, results, LABELS)
    return results


def main():
    parser = argparse.ArgumentParser(description="Классификация отзывов RuReviews")
    parser.add_argument("--part", choices=("настройка", "контроль"), default="настройка")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run(args.part, args.output)
    for method, (_, accuracy, _, _, size) in results.items():
        print(f"{method}: доля верных {accuracy:.2%}, признаков {size}")


if __name__ == "__main__":
    main()
