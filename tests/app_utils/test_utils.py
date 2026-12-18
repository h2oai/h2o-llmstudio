import asyncio
from types import SimpleNamespace

import pytest

from llm_studio.app_utils.utils import (
    get_memory_usage,
    kaggle_download,
    kaggle_download_args,
    s3_file_options,
    start_process,
)

GIB = 1024**3
HOST_MEMORY = SimpleNamespace(total=64 * GIB, used=10 * GIB)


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


@pytest.fixture
def host_memory(mocker):
    mocker.patch(
        "llm_studio.app_utils.utils.psutil.virtual_memory", return_value=HOST_MEMORY
    )


def write_cgroup_files(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


@pytest.mark.parametrize(
    "files, expected",
    [
        pytest.param(
            {
                "memory.max": f"{2 * GIB}\n",
                "memory.current": f"{GIB + GIB // 2}\n",
                "memory.stat": f"anon 1\ninactive_anon 999\ninactive_file {GIB // 2}\n",
            },
            (GIB, 2 * GIB),
            id="cgroup v2, inactive file cache is not counted",
        ),
        pytest.param(
            {
                "memory/memory.limit_in_bytes": f"{2 * GIB}\n",
                "memory/memory.usage_in_bytes": f"{GIB + GIB // 2}\n",
                "memory/memory.stat": f"cache 1\ntotal_inactive_file {GIB // 2}\n",
            },
            (GIB, 2 * GIB),
            id="cgroup v1, inactive file cache is not counted",
        ),
        pytest.param(
            {"memory.max": f"{2 * GIB}\n", "memory.current": f"{GIB}\n"},
            (GIB, 2 * GIB),
            id="no stat file, usage is taken as is",
        ),
        pytest.param(
            {
                "memory.max": f"{2 * GIB}\n",
                "memory.current": f"{GIB}\n",
                "memory.stat": f"inactive_file {2 * GIB}\n",
            },
            (0, 2 * GIB),
            id="usage never gets negative",
        ),
    ],
)
def test_get_memory_usage_reports_the_container_limit(
    host_memory, tmp_path, files, expected
):
    write_cgroup_files(tmp_path, files)

    assert get_memory_usage(str(tmp_path)) == expected


@pytest.mark.parametrize(
    "files",
    [
        pytest.param({}, id="no cgroup files"),
        pytest.param(
            {"memory.max": "max\n", "memory.current": "100\n"},
            id="cgroup v2 without limit",
        ),
        pytest.param(
            {
                "memory/memory.limit_in_bytes": "9223372036854771712\n",
                "memory/memory.usage_in_bytes": "100\n",
            },
            id="cgroup v1 without limit",
        ),
        pytest.param(
            {"memory.max": f"{128 * GIB}\n", "memory.current": "100\n"},
            id="limit above the memory of the machine",
        ),
        pytest.param({"memory.max": f"{2 * GIB}\n"}, id="no usage file"),
    ],
)
def test_get_memory_usage_without_limit_reports_the_machine(
    host_memory, tmp_path, files
):
    write_cgroup_files(tmp_path, files)

    assert get_memory_usage(str(tmp_path)) == (HOST_MEMORY.used, HOST_MEMORY.total)
