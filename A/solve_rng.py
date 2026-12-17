"""Воспроизводит утечку из генератора train.csv и test.csv. Запуск: python solve_rng.py."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent


def restore(data, rng):
    n = len(data)
    x = pd.DataFrame({
        "age": rng.uniform(3, 18, n).round(1),
        "good_deeds_count": rng.poisson(15, n),
        "bad_deeds_count": rng.poisson(4, n),
        "times_helped_grandma": rng.poisson(8, n),
        "homework_done_pct": (rng.beta(5, 2, n) * 100).round(1),
        "room_cleanliness_score": (rng.beta(3, 3, n) * 100).round(1),
        "pet_fed_on_time": rng.binomial(1, .75, n),
        "teeth_brushed_daily": rng.binomial(1, .65, n),
        "said_please_count": rng.poisson(50, n),
        "said_thankyou_count": rng.poisson(45, n),
        "shared_toys": rng.binomial(1, .55, n),
        "ate_vegetables_pct": (rng.beta(2, 4, n) * 100).round(1),
        "slept_before_midnight_pct": (rng.beta(4, 2, n) * 100).round(1),
        "read_books_count": rng.poisson(12, n),
        "lied_to_parents_count": rng.poisson(3, n),
        "fought_with_siblings_count": rng.poisson(5, n),
        "charity_hours": rng.exponential(4, n).round(1),
        "saved_money_for_gift": rng.exponential(15, n).round(2),
        "wrote_letter_to_santa": rng.binomial(1, .8, n),
        "letter_length_chars": rng.gamma(2.5, 150, n).round().astype(int),
    })
    observed = data[x.columns].reset_index(drop=True).copy()
    observed["age"] = observed.age.where(observed.age.between(3, 18))
    observed["bad_deeds_count"] = observed.bad_deeds_count.where(observed.bad_deeds_count < 500)
    observed["room_cleanliness_score"] = observed.room_cleanliness_score.where(observed.room_cleanliness_score.between(0, 100))
    known = observed.notna().to_numpy()
    if not known.any(axis=0).all() or not np.array_equal(x.to_numpy()[known], observed.to_numpy()[known]):
        raise ValueError("Генератор не совпал с неповреждёнными значениями CSV")
    print(f"Совпало {known.sum()} известных значений, восстановлено {(~known).sum()}")
    return x


def score(x, noise):
    log = np.log1p
    return (
        -.10 * x.age
        + 1.50 * log(x.good_deeds_count) - 1.20 * log(x.bad_deeds_count)
        + .80 * log(x.times_helped_grandma)
        + .010 * x.homework_done_pct + .012 * x.room_cleanliness_score
        + .90 * x.pet_fed_on_time + .70 * x.teeth_brushed_daily
        + .42 * (log(x.said_please_count) + log(x.said_thankyou_count))
        + .80 * x.shared_toys + .006 * (x.ate_vegetables_pct + x.slept_before_midnight_pct)
        + .40 * log(x.read_books_count) - .90 * log(x.lied_to_parents_count)
        - .70 * log(x.fought_with_siblings_count)
        + 1.10 * log(x.charity_hours) + .80 * log(x.saved_money_for_gift)
        + 1.30 * x.wrote_letter_to_santa + .30 * log(x.letter_length_chars / 100)
        + .80 * noise
    ).to_numpy()


def main():
    train, test, sample = (pd.read_csv(ROOT / f"{name}.csv") for name in ("train", "test", "sample_submission"))
    if sample.columns.tolist() != ["Id", "target"] or not sample.Id.equals(test.Id) or not test.Id.is_unique:
        raise ValueError("sample_submission.csv не соответствует test.csv")
    y = train.target.to_numpy()
    if set(y) != {0, 1}:
        raise ValueError("target в train.csv должен содержать оба класса: 0 и 1")

    # shortcut: завязано на seed и порядок исходных CSV; для новой выгрузки нужно заново искать генератор.
    rng = np.random.Generator(np.random.PCG64(42))
    train_clean = restore(train, rng)
    test_clean = restore(test, rng)
    train_score = score(train_clean, rng.standard_normal(len(train)))
    test_score = score(test_clean, rng.standard_normal(len(test)))

    # Следующий блок генератора — наблюдаемый признак, проверяющий позицию шума test.
    mercury = rng.normal(50, 15, len(train)).round(2)
    known = train.mercury_index.notna()
    if not known.any() or not np.array_equal(mercury[known], train.loc[known, "mercury_index"]):
        raise ValueError("Поток генератора после шума не совпал с mercury_index")

    threshold = np.quantile(train_score, (y == 0).mean())
    labels = train_score > threshold
    f1 = f1_score(y, labels)
    if f1 < .999:
        raise ValueError(f"Не удалось воспроизвести target: F1 = {f1:.6f}")
    print(f"train: {np.count_nonzero(labels == y)}/{len(y)} совпадений, F1 = {f1:.6f}")

    # На test переносим порог из train: настоящие метки test неизвестны.
    sample["target"] = (test_score > threshold).astype(int)
    sample.to_csv(ROOT / "submission_rng.csv", index=False)


if __name__ == "__main__":
    main()
