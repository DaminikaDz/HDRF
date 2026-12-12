"""Potok danych E1 (e1_data.py) na malym sztucznym zbiorze w ukladzie katalogow kamienia 2."""

import json

import numpy as np
import pandas as pd
import pytest

import e1_data

N = 40
HEADER = """@relation demo
@attribute id numeric
@attribute 'x num' numeric
@attribute colour {'red','green blue',dark}
@attribute const numeric
@attribute mostly_missing numeric
@attribute note string
@attribute phone numeric
@attribute ignored numeric
"""


def _rows(task):
    colours = ["red", "'green blue'", "dark", "?"]
    for i in range(N):
        target = ("yes" if i % 2 else "no") if task == "classification" else f"{i / 4:.2f}"
        missing = "1.0" if i < 3 else "?"
        yield f"{i},{i * 0.5},{colours[i % 4]},1,{missing},'txt {i}',{1000 + i},{i},{target}"


def make_task(root, task="classification", task_id=900, data_id=9000, p_after_j1=2, repeats=1):
    """Struktura dane/openml: arff/, opis/, zadania/<task_id>/splits.arff oraz lista zadan."""
    data = root / "openml"
    for sub in ("arff", "opis", f"zadania/{task_id}"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    target = "@attribute target {no,yes}\n" if task == "classification" else "@attribute target numeric\n"
    (data / "arff" / f"{data_id}.arff").write_text(
        HEADER + target + "@data\n" + "\n".join(_rows(task)) + "\n", encoding="utf-8")
    (data / "opis" / f"{data_id}.json").write_text(
        json.dumps({"ignore_attribute": ["ignored"], "row_id_attribute": "id"}), encoding="utf-8")
    splits = ["@relation splits", "@attribute type {TRAIN,TEST}", "@attribute rowid numeric",
              "@attribute repeat numeric", "@attribute fold numeric", "@data"]
    for repeat in range(repeats):
        order = np.random.default_rng(repeat).permutation(N)
        for fold in range(10):
            test = set(order[4 * fold:4 * fold + 4].tolist())
            splits += [f"{'TEST' if r in test else 'TRAIN'},{r},{repeat},{fold}" for r in range(N)]
    (data / "zadania" / str(task_id) / "splits.arff").write_text("\n".join(splits) + "\n")
    listing = root / "e1_zbiory.csv"
    pd.DataFrame([{"task_id": task_id, "data_id": data_id, "nazwa": "demo", "zadanie": task,
                   "zrodlo": "test", "target": "target", "n": N, "p_po_J1": p_after_j1,
                   "kol_id": "phone", "klasy": 2 if task == "classification" else ""}]
                 ).to_csv(listing, index=False)
    return data, listing


@pytest.fixture
def fake(tmp_path, monkeypatch):
    def build(**kwargs):
        data, listing = make_task(tmp_path, **kwargs)
        monkeypatch.setattr(e1_data, "DATA", data)
        monkeypatch.setattr(e1_data, "LIST", listing)
        return data
    return build


def test_parse_dense_arff(tmp_path):
    data, _ = make_task(tmp_path)
    frame = e1_data._parse_arff(data / "arff" / "9000.arff")
    assert frame.shape == (N, 9)
    assert list(frame.columns[:3]) == ["id", "x num", "colour"]
    assert list(frame["colour"].cat.categories) == ["red", "green blue", "dark"]
    assert frame["colour"].iloc[1] == "green blue" and pd.isna(frame["colour"].iloc[3])
    assert frame["mostly_missing"].isna().sum() == N - 3
    assert frame["note"].iloc[5] == "txt 5"
    assert frame["x num"].dtype == float


def test_parse_sparse_arff(tmp_path):
    path = tmp_path / "sparse.arff"
    path.write_text("@relation s\n@attribute a numeric\n@attribute b numeric\n@attribute c numeric\n"
                    "@data\n{0 1.5, 2 3}\n{1 2}\n{}\n")
    frame = e1_data._parse_arff(path)
    np.testing.assert_array_equal(frame.to_numpy(), [[1.5, 0, 3], [0, 2, 0], [0, 0, 0]])


def test_read_dataset_uses_pickle_cache(fake):
    data = fake()
    first, desc = e1_data.read_dataset(9000)
    assert (data / "pkl" / "9000.pkl").is_file()
    assert desc["row_id_attribute"] == "id"
    (data / "arff" / "9000.arff").write_text("uszkodzony plik")  # drugi odczyt idzie z pkl
    second, _ = e1_data.read_dataset(9000)
    pd.testing.assert_frame_equal(first, second)


def test_load_classification_task(fake):
    fake()
    task = e1_data.load_e1_task(900)
    # Usuniete: id (row_id), ignored (ignore_attribute), const i mostly_missing (J1), note (tekst),
    # phone (kolumna typu ID z raportu jakosci).
    assert task.feature_names == ("x num", "colour")
    assert task.X.shape == (N, 2) and task.task_type == "classification"
    np.testing.assert_array_equal(task.X[:4, 1], [0.0, 1.0, 2.0, np.nan])  # kody poziomow, '?' -> NaN
    assert set(task.y) == {"yes", "no"}
    assert len(task.folds) == 10
    tests = np.concatenate([f.test_idx for f in task.folds])
    np.testing.assert_array_equal(np.sort(tests), np.arange(N))
    for f in task.folds:
        assert not set(f.train_idx) & set(f.test_idx)


def test_load_regression_task(fake):
    fake(task="regression")
    task = e1_data.load_e1_task(900)
    assert task.y.dtype == np.float64 and task.y[3] == pytest.approx(0.75)


def test_only_first_cv_repeat(fake):
    fake(repeats=3)  # jak zadania CTR23 z n < 1000 (10 powtorzen CV)
    task = e1_data.load_e1_task(900)
    order = np.random.default_rng(0).permutation(N)
    assert {f.repeat for f in task.folds} == {0}
    np.testing.assert_array_equal(np.sort(task.folds[0].test_idx), np.sort(order[:4]))


def test_size_mismatch_with_milestone_2_rejected(fake):
    fake(p_after_j1=3)
    with pytest.raises(ValueError, match="kamienia 2"):
        e1_data.load_e1_task(900)


def test_unknown_task_rejected(fake):
    fake()
    with pytest.raises(ValueError, match="nie ma"):
        e1_data.load_e1_task(12345)


def test_j7_subsample_keeps_folds(fake, monkeypatch):
    fake()
    monkeypatch.setattr(e1_data, "J7_MAX_ROWS", 30)
    task = e1_data.load_e1_task(900)
    assert task.X.shape == (30, 2)
    tests = np.concatenate([f.test_idx for f in task.folds])
    np.testing.assert_array_equal(np.sort(tests), np.arange(30))


def test_experimental_task_list():
    tasks = e1_data.e1_tasks()
    assert len(tasks) == 74
    assert tasks.task_id.is_unique and tasks.data_id.is_unique
    counts = tasks.groupby(["zadanie", "zrodlo"]).size().to_dict()
    assert counts == {("classification", "CC18"): 45, ("regression", "CTR23"): 29}
    cls = tasks[tasks.zadanie == "classification"]
    assert (cls.klasy.astype(int) >= 2).all()
    assert (tasks[tasks.zadanie == "regression"].klasy == "").all()
    assert (tasks.p_po_J1 >= 1).all() and (tasks.n >= 500).all()
