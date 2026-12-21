import asyncio
import os
from types import SimpleNamespace

import pytest

from llm_studio.app_utils.sections import dataset


@pytest.mark.parametrize(
    "name, expected", [("../../escape", "..-..-escape"), ("a/b", "a-b")]
)
def test_import_keeps_dataset_in_data_dir(tmp_path, monkeypatch, name, expected):
    data_dir = os.path.join(str(tmp_path), "data", "user")
    import_path = os.path.join(data_dir, "tmp")
    os.makedirs(import_path)
    added = []

    class Client(dict):
        app_db = SimpleNamespace(add_dataset=added.append)

    async def noop(q, *args, **kwargs):
        pass

    monkeypatch.setattr(dataset, "clean_dashboard", noop)
    monkeypatch.setattr(dataset, "dataset_list", noop)
    monkeypatch.setattr(dataset, "save_config_yaml", lambda *args: None)
    cfg = SimpleNamespace(
        dataset=SimpleNamespace(
            train_dataframe=os.path.join(import_path, "train.csv"),
            validation_dataframe="None",
        )
    )
    q = SimpleNamespace(
        client=Client(
            {
                "dataset/import/name": name,
                "dataset/import/path": import_path,
                "dataset/import/cfg": cfg,
                "dataset/import/cfg_file": "text_causal_language_modeling_config",
                "dataset/import/id": None,
            }
        )
    )

    loop = asyncio.new_event_loop()
    loop.run_until_complete(dataset.dataset_import(q, step=6))
    loop.close()

    new_path = os.path.join(data_dir, expected)
    assert os.path.isdir(new_path)
    assert sorted(os.listdir(tmp_path)) == ["data"]
    assert [(d.name, d.path) for d in added] == [(expected, new_path)]
