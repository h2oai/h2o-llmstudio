import asyncio
from types import SimpleNamespace

import pytest

from llm_studio.app_utils.utils import (
    kaggle_download,
    kaggle_download_args,
    s3_file_options,
    start_process,
)


@pytest.mark.parametrize(
    "use_deepspeed, expected",
    [(False, "CUDA_VISIBLE_DEVICES=3,1"), (True, "localhost:3,1")],
)
def test_start_process_maps_gpu_ids_to_visible_devices(
    mocker, monkeypatch, use_deepspeed, expected
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,1")
    popen = mocker.patch("llm_studio.app_utils.utils.subprocess.Popen")
    cfg = SimpleNamespace(
        output_directory="output",
        environment=SimpleNamespace(use_deepspeed=use_deepspeed),
    )

    start_process(cfg, gpu_list=["1", "2"], process_queue=[], env_vars={})

    assert expected in popen.call_args.args[0]


@pytest.mark.parametrize(
    "bucket, list_args",
    [
        ("s3://bucket", {"Delimiter": "/"}),
        ("bucket/", {"Delimiter": "/"}),
        ("bucket/folder", {"Prefix": "folder/"}),
        ("bucket/folder/", {"Prefix": "folder/"}),
    ],
)
def test_s3_file_options_list_args(mocker, bucket, list_args):
    s3 = mocker.patch("llm_studio.app_utils.utils.s3_session").return_value
    s3.Bucket.return_value.objects.filter.return_value = [
        SimpleNamespace(key=key) for key in ["folder/", "train.csv", "image.png"]
    ]

    assert s3_file_options(bucket, "", "") == ["train.csv"]
    s3.Bucket.assert_called_once_with("bucket")
    s3.Bucket.return_value.objects.filter.assert_called_once_with(**list_args)


@pytest.mark.parametrize(
    "command, args",
    [
        (
            "kaggle competitions download -c titanic",
            ["competitions", "download", "titanic"],
        ),
        (
            "kaggle competitions download titanic",
            ["competitions", "download", "titanic"],
        ),
        (
            "kaggle datasets download -d owner/my-data_1.0",
            ["datasets", "download", "owner/my-data_1.0"],
        ),
        (
            " kaggle  kernels output -k owner/notebook ",
            ["kernels", "output", "owner/notebook"],
        ),
    ],
)
def test_kaggle_download_args_accepts_downloads(command, args):
    assert kaggle_download_args(command) == args


@pytest.mark.parametrize(
    "command",
    [
        "",
        "python -c __import__('os').system('id')",
        "bash -c id",
        "env kaggle competitions download -c titanic",
        "/tmp/kaggle competitions download -c titanic",
        "kaggle competitions submit -c titanic",
        "kaggle competitions download",
        "kaggle competitions download -c owner/titanic",
        "kaggle datasets download titanic",
        "kaggle datasets download -c owner/data",
        "kaggle competitions download -c titanic -p /tmp",
        "kaggle competitions download -p /tmp titanic",
        "kaggle competitions download -c -titanic",
        "kaggle datasets download ../../etc",
        "kaggle competitions download titanic;id",
        "kaggle competitions download $(id)",
    ],
)
def test_kaggle_download_args_rejects_other_commands(command):
    with pytest.raises(ValueError):
        kaggle_download_args(command)


def test_kaggle_download_runs_only_kaggle(mocker, tmp_path):
    mocker.patch("llm_studio.app_utils.utils.get_data_dir", return_value=tmp_path)
    mocker.patch(
        "llm_studio.app_utils.utils.get_valid_temp_data_folder",
        side_effect=lambda q, path: path,
    )
    run = mocker.patch("llm_studio.app_utils.utils.subprocess.run")

    loop = asyncio.new_event_loop()
    path, name = loop.run_until_complete(
        kaggle_download(None, "kaggle datasets download -d owner/data", "user", "key")
    )
    loop.close()

    assert name == "data"
    run.assert_called_once()
    assert run.call_args.args[0] == [
        "kaggle",
        "datasets",
        "download",
        "owner/data",
        "-p",
        path,
    ]
    assert run.call_args.kwargs["env"]["KAGGLE_USERNAME"] == "user"
    assert run.call_args.kwargs["env"]["KAGGLE_KEY"] == "key"
    assert run.call_args.kwargs["check"] is True


def test_kaggle_download_rejects_before_running(mocker):
    run = mocker.patch("llm_studio.app_utils.utils.subprocess.run")

    loop = asyncio.new_event_loop()
    with pytest.raises(ValueError):
        loop.run_until_complete(kaggle_download(None, "bash -c id", "user", "key"))
    loop.close()

    run.assert_not_called()
