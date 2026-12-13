"""Подготовка опубликованной таблицы RuReviews для занятия 11."""

import argparse
import csv
import gzip
import re
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split


LABELS = {
    "negative": "отрицательный",
    "neautral": "нейтральный",
    "positive": "положительный",
}
WORDS = re.compile(r"\b[а-яё]+\b")


def prepare(source, destination):
    groups = defaultdict(list)
    empty = 0
    with source.open(encoding="utf-8-sig", newline="") as file:
        for number, row in enumerate(csv.DictReader(file, delimiter="\t"), start=1):
            review = row["review"].strip()
            key = tuple(WORDS.findall(review.lower()))
            if not key:
                empty += 1
                continue
            if row["sentiment"] not in LABELS:
                raise ValueError(f"Неизвестная метка в отзыве {number}.")
            groups[key].append((number, review, LABELS[row["sentiment"]]))

    unique = []
    repeated = conflicting = 0
    for items in groups.values():
        if len({item[2] for item in items}) > 1:
            conflicting += len(items)
            continue
        unique.append(items[0])
        repeated += len(items) - 1

    texts, control = train_test_split(
        unique, test_size=0.20, random_state=42, stratify=[row[2] for row in unique]
    )
    train, validation = train_test_split(
        texts, test_size=0.25, random_state=42, stratify=[row[2] for row in texts]
    )
    parts = {"обучение": train, "настройка": validation, "контроль": control}
    with gzip.open(destination, "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("номер", "текст", "метка", "часть"))
        for part, rows in parts.items():
            writer.writerows((*row, part) for row in sorted(rows))
            print(part, len(rows), dict(Counter(row[2] for row in rows)))

    print(f"Без русских слов: {empty}. Повторные строки: {repeated}.")
    print(f"Строки в группах с разными метками: {conflicting}. Осталось: {len(unique)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("rureviews.csv.gz"))
    arguments = parser.parse_args()
    prepare(arguments.source, arguments.output)
