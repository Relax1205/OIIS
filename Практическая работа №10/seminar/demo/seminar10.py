import csv
import re
from collections import Counter
from pathlib import Path
import pymorphy3

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "results"
OUTPUT.mkdir(exist_ok=True)
text = (BASE / "text.txt").read_text(encoding="utf-8")
tokens = re.findall(r"[а-яё]+", text.lower())
if not tokens:
    raise ValueError("В тексте нет русских слов.")
morph = pymorphy3.MorphAnalyzer()
rows = []
lemmas = []
for token in tokens:
    variants = morph.parse(token)
    best = variants[0]
    lemma = best.normal_form
    lemmas.append(lemma)
    rows.append((token, lemma, str(best.tag), best.score))
form_counts = Counter(tokens)
lemma_counts = Counter(lemmas)
ordered = sorted(lemma_counts.items(), key=lambda item: (-item[1], item[0]))
with (OUTPUT / "analysis.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file, delimiter=";")
    writer.writerow(["словоформа", "лемма", "разбор", "оценка"])
    writer.writerows(rows)
with (OUTPUT / "frequencies.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file, delimiter=";")
    writer.writerow(["лемма", "число", "доля"])
    for lemma, count in ordered:
        writer.writerow([lemma, count, count / len(lemmas)])
with (OUTPUT / "ambiguity.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file, delimiter=";")
    writer.writerow(["словоформа", "лемма", "разбор", "оценка"])
    for form in ("стали", "все", "всё", "печь"):
        for variant in morph.parse(form):
            writer.writerow([form, variant.normal_form, str(variant.tag), variant.score])
print("Число слов:", len(tokens))
print("Различных словоформ:", len(form_counts))
print("Различных лемм:", len(lemma_counts))
print("Сумма частот:", sum(lemma_counts.values()))
print("Первые десять лемм:")
for lemma, count in ordered[:10]:
    print(lemma, count)
print("Результаты:", OUTPUT)
