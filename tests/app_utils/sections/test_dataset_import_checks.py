import os
from types import SimpleNamespace

import pandas as pd
import pytest
from h2o_wave import Expando

from llm_studio.app_utils.config import default_cfg
from llm_studio.app_utils.sections import dataset as dataset_section
from llm_studio.app_utils.utils import load_problem_type_config, parse_ui_elements
from tests.app_utils.sections.test_experiment_rename import _run_async


async def _noop():
    pass


def _make_q(**client):
    return SimpleNamespace(args=Expando(), client=Expando(client))


def _record_calls(monkeypatch, name):
    calls = []

    async def record(q, step, **kwargs):
        calls.append((step, kwargs))

    monkeypatch.setattr(dataset_section, name, record)
    return calls


def _parse_dataset_elements(cfg, q):
    return parse_ui_elements(
        cfg=cfg, q=q, limit=default_cfg.dataset_keys, pre="dataset/import/cfg/"
    )


def _make_folder(path, filename="train.csv"):
    os.makedirs(path)
    with open(os.path.join(path, filename), "w") as f:
        f.write("prompt,answer\n")
    return str(path)


def test_merge_refuses_unknown_target(tmp_path, monkeypatch) -> None:
    merge = dataset_section.dataset_merge
    calls = _record_calls(monkeypatch, "dataset_merge")
    current_dir = _make_folder(tmp_path / "current")
    target_dir = _make_folder(tmp_path / "target", "other.csv")
    datasets = pd.DataFrame({"id": [1], "path": [str(tmp_path / "known")]})
    q = _make_q(
        app_db=SimpleNamespace(get_datasets_df=lambda: datasets),
        **{"dataset/import/path": current_dir},
    )
    q.args["dataset/merge/target"] = target_dir

    _run_async(merge(q, step=2))

    assert calls == [(1, {"error": "Please select an existing dataset"})]
    assert os.listdir(current_dir) == ["train.csv"]
    assert os.listdir(target_dir) == ["other.csv"]


@pytest.mark.parametrize("name", ["../escaped", "a/b", "a\\b", ".."])
def test_import_refuses_dataset_name_with_path_parts(
    tmp_path, monkeypatch, name
) -> None:
    dataset_import = dataset_section.dataset_import
    calls = _record_calls(monkeypatch, "dataset_import")
    monkeypatch.setattr(dataset_section, "get_unique_dataset_name", lambda q, n: n)
    monkeypatch.setattr(dataset_section, "clean_dashboard", lambda q, mode: _noop())
    import_path = _make_folder(tmp_path / "data" / "user" / "upload")
    q = _make_q(
        **{"dataset/import/name": name, "dataset/import/path": import_path},
    )

    for step in [4, 6]:
        _run_async(dataset_import(q, step=step))

    assert [step for step, _ in calls] == [3, 3]
    assert all("must not contain" in kwargs["error"] for _, kwargs in calls)
    assert os.listdir(import_path) == ["train.csv"]


def test_create_dataset_refuses_unknown_problem_type(tmp_path, monkeypatch) -> None:
    dataset_import = dataset_section.dataset_import
    calls = _record_calls(monkeypatch, "dataset_import")
    monkeypatch.setattr(dataset_section, "clean_dashboard", lambda q, mode: _noop())
    import_path = _make_folder(tmp_path / "data" / "user" / "upload")
    q = _make_q(
        app_db=SimpleNamespace(_session=SimpleNamespace(rollback=lambda: None)),
        **{
            "dataset/import/name": "renamed",
            "dataset/import/path": import_path,
            "dataset/import/cfg_file": "../../escaped",
        },
    )

    _run_async(dataset_import(q, step=6))

    assert calls == [(2, {"error": "Unknown problem type"})]
    assert os.listdir(import_path) == ["train.csv"]


@pytest.mark.parametrize(
    "cfg_file",
    [
        "base",
        "../../tmp/evil",
        "text_causal_language_modeling_config/../base",
        "text_causal_language_modeling_config_evil",
    ],
)
def test_load_problem_type_config_refuses_unknown_name(cfg_file) -> None:
    with pytest.raises(ValueError, match="Unknown problem type"):
        load_problem_type_config(cfg_file)


def test_load_problem_type_config_loads_problem_type() -> None:
    cfg = load_problem_type_config("text_causal_language_modeling_config")

    assert cfg.problem_type == "text_causal_language_modeling"


@pytest.fixture
def import_cfg():
    return load_problem_type_config("text_causal_language_modeling_config")


@pytest.mark.parametrize("outside", ["/etc/passwd", "../upload_other/train.csv"])
def test_parse_ui_elements_refuses_file_outside_dataset(
    tmp_path, import_cfg, outside
) -> None:
    import_path = _make_folder(tmp_path / "upload")
    _make_folder(tmp_path / "upload_other")
    q = _make_q(
        **{
            "dataset/import/path": import_path,
            "dataset/import/cfg/train_dataframe": os.path.join(import_path, outside),
        }
    )

    with pytest.raises(ValueError, match="Train Dataframe is not a file"):
        _parse_dataset_elements(import_cfg, q)


def test_parse_ui_elements_accepts_file_in_dataset(tmp_path, import_cfg) -> None:
    import_path = _make_folder(tmp_path / "upload")
    train_path = os.path.join(import_path, "train.csv")
    q = _make_q(
        **{
            "dataset/import/path": import_path,
            "dataset/import/cfg/train_dataframe": train_path,
            "dataset/import/cfg/validation_dataframe": "None",
        }
    )

    cfg = _parse_dataset_elements(import_cfg, q)

    assert cfg.dataset.train_dataframe == train_path
    assert cfg.dataset.validation_dataframe == "None"
