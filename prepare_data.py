import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen


URL = ("https://api.kaggle.com/v1/datasets/download/"
       "matthieugimbert/french-bakery-daily-sales?dataset_version_number=1")
SHA256 = "af5eede55b6eb2efb6bebb0e6dd1a51568c7eb73554d2f8ad2563081025681b2"
CACHE = Path("data/raw/bakery-v1.zip")
OUTPUT = Path("data/processed")
PRODUCT = "TRADITIONAL BAGUETTE"
PERIODS = {
    "train": ("2021-01-01", "2022-01-01"),
    "validation": ("2022-01-01", "2022-05-01"),
    "test": ("2022-05-01", "2022-10-01"),
}


def read_source(archive=None):
    if archive is not None:
        payload = Path(archive).read_bytes()
    elif CACHE.exists():
        payload = CACHE.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        raw = source.read("Bakery sales.csv")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("CSV отличается от проверенной версии French bakery daily sales v1")
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(payload)
    return csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))


def aggregate(rows):
    eligible = set()
    counts = {}
    for row in rows:
        day, time = row["date"], row["time"]
        if not "16:00" <= time < "19:00":
            continue
        quantity = int(float(row["Quantity"]))
        if quantity <= 0:
            continue
        if time < "17:30":
            eligible.add(day)
        if row["article"] != PRODUCT:
            continue
        minutes = int(time[:2]) * 60 + int(time[3:]) - (17 * 60 + 30)
        index = 0 if minutes < 0 else 1 + minutes // 15
        counts.setdefault(day, [0] * 7)[index] += quantity
    return {day: counts.get(day, [0] * 7) for day in sorted(eligible)}


def prepare(archive=None):
    days = aggregate(read_source(archive))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for split, (start, end) in PERIODS.items():
        with (OUTPUT / f"{split}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["date", "prior", "q0", "q1", "q2", "q3", "q4", "q5"])
            writer.writerows([day, *counts] for day, counts in days.items() if start <= day < end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Собрать вечерние ряды продаж из архива Kaggle")
    parser.add_argument("--zip", type=Path, help="Путь к локальному архиву версии 1")
    prepare(parser.parse_args().zip)
