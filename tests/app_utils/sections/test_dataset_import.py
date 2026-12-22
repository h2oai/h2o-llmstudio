import asyncio
import os
from types import SimpleNamespace

from llm_studio.app_utils.sections import dataset


def test_import_moves_dataset_to_named_folder(tmp_path, monkeypatch):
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
                "dataset/import/name": "renamed",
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

    new_path = os.path.join(data_dir, "renamed")
    assert os.listdir(data_dir) == ["renamed"]
    assert [(d.name, d.path) for d in added] == [("renamed", new_path)]
