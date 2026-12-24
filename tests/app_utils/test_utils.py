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
    mocker.patch(
        "llm_studio.app_utils.utils.get_memory_usage", return_value=(GIB, 4 * GIB)
    )
    popen = mocker.patch("llm_studio.app_utils.utils.subprocess.Popen")
    cfg = SimpleNamespace(
        output_directory="output",
        environment=SimpleNamespace(use_deepspeed=use_deepspeed),
    )

    start_process(cfg, gpu_list=["1", "2"], process_queue=[], env_vars={})

    assert expected in popen.call_args.args[0]


def test_start_process_logs_the_memory_of_the_container(mocker):
    mocker.patch("llm_studio.app_utils.utils.subprocess.Popen")
    mocker.patch(
        "llm_studio.app_utils.utils.get_memory_usage", return_value=(GIB, 4 * GIB)
    )
    logger = mocker.patch("llm_studio.app_utils.utils.logger")
    cfg = SimpleNamespace(
        output_directory="output",
        environment=SimpleNamespace(use_deepspeed=False),
    )

    start_process(cfg, gpu_list=[], process_queue=[], env_vars={})

    logger.info.assert_any_call("Percentage of RAM memory used: 25.0")


def test_start_process_does_not_start_if_the_memory_cannot_be_read(mocker):
    popen = mocker.patch("llm_studio.app_utils.utils.subprocess.Popen")
    mocker.patch(
        "llm_studio.app_utils.utils.get_memory_usage", side_effect=OSError("no usage")
    )
    cfg = SimpleNamespace(
        output_directory="output",
        environment=SimpleNamespace(use_deepspeed=False),
    )

    with pytest.raises(OSError):
        start_process(cfg, gpu_list=[], process_queue=[], env_vars={})

    popen.assert_not_called()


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
                "memory.max": f"{4 * GIB}\n",
                "memory.current": f"{3 * GIB}\n",
                "memory.stat": (
                    "anon 1\n"
                    "inactive_anon 999\n"
                    "active_anon 888\n"
                    f"inactive_file {GIB // 2}\n"
                    f"active_file {GIB}\n"
                ),
            },
            (GIB + GIB // 2, 4 * GIB),
            id="cgroup v2, inactive and active file cache are not counted",
        ),
        pytest.param(
            {
                "memory/memory.limit_in_bytes": f"{4 * GIB}\n",
                "memory/memory.usage_in_bytes": f"{3 * GIB}\n",
                "memory/memory.stat": (
                    "cache 1\n"
                    "inactive_file 999\n"
                    "active_file 888\n"
                    f"total_inactive_file {GIB // 2}\n"
                    f"total_active_file {GIB}\n"
                ),
            },
            (GIB + GIB // 2, 4 * GIB),
            id="cgroup v1, inactive and active file cache are not counted",
        ),
        pytest.param(
            {
                "memory.max": f"{2 * GIB}\n",
                "memory.current": f"{GIB}\n",
                "memory.stat": "inactive_file 0\nactive_file 0\n",
            },
            (GIB, 2 * GIB),
            id="no file cache",
        ),
        pytest.param(
            {
                "memory.max": f"{2 * GIB}\n",
                "memory.current": f"{GIB}\n",
                "memory.stat": f"inactive_file {GIB}\nactive_file {GIB}\n",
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
        pytest.param(
            {"memory.max": "max\n", "memory.current": "not a number\n"},
            id="usage is not read if there is no limit",
        ),
    ],
)
def test_get_memory_usage_without_limit_reports_the_machine(
    host_memory, tmp_path, files
):
    write_cgroup_files(tmp_path, files)

    assert get_memory_usage(str(tmp_path)) == (HOST_MEMORY.used, HOST_MEMORY.total)


V2_LIMIT = {"memory.max": f"{2 * GIB}\n"}
V2_USAGE = {"memory.current": f"{GIB}\n"}
V2_STAT = {"memory.stat": "inactive_file 1\nactive_file 1\n"}
V1_LIMIT = {"memory/memory.limit_in_bytes": f"{2 * GIB}\n"}
V1_USAGE = {"memory/memory.usage_in_bytes": f"{GIB}\n"}
V1_STAT = {"memory/memory.stat": "total_inactive_file 1\ntotal_active_file 1\n"}


@pytest.mark.parametrize(
    "files, error, message",
    [
        pytest.param(
            {**V2_LIMIT, **V2_STAT},
            FileNotFoundError,
            "memory.current",
            id="cgroup v2, no usage file",
        ),
        pytest.param(
            {**V2_LIMIT, **V2_USAGE},
            FileNotFoundError,
            "memory.stat",
            id="cgroup v2, no stat file",
        ),
        pytest.param(
            {**V2_LIMIT, **V2_USAGE, "memory.stat": "inactive_file 1\n"},
            ValueError,
            "'active_file'",
            id="cgroup v2, no active_file in the stat file",
        ),
        pytest.param(
            {**V2_LIMIT, **V2_USAGE, "memory.stat": "active_file 1\n"},
            ValueError,
            "'inactive_file'",
            id="cgroup v2, no inactive_file in the stat file",
        ),
        pytest.param(
            {**V2_LIMIT, **V2_USAGE, "memory.stat": "active_file 1\ninactive_file x\n"},
            ValueError,
            "'inactive_file'",
            id="cgroup v2, value in the stat file is not a number",
        ),
        pytest.param(
            {"memory.max": "lots\n", **V2_USAGE, **V2_STAT},
            ValueError,
            "memory.max",
            id="cgroup v2, limit is not a number",
        ),
        pytest.param(
            {**V2_LIMIT, "memory.current": "\n", **V2_STAT},
            ValueError,
            "memory.current",
            id="cgroup v2, usage is empty",
        ),
        pytest.param(
            {**V1_LIMIT, **V1_STAT},
            FileNotFoundError,
            "memory.usage_in_bytes",
            id="cgroup v1, no usage file",
        ),
        pytest.param(
            {**V1_LIMIT, **V1_USAGE},
            FileNotFoundError,
            "memory.stat",
            id="cgroup v1, no stat file",
        ),
        pytest.param(
            {
                **V1_LIMIT,
                **V1_USAGE,
                "memory/memory.stat": "total_inactive_file 1\nactive_file 1\n",
            },
            ValueError,
            "'total_active_file'",
            id="cgroup v1, no total_active_file in the stat file",
        ),
    ],
)
def test_get_memory_usage_raises_if_the_usage_cannot_be_read(
    host_memory, tmp_path, files, error, message
):
    write_cgroup_files(tmp_path, files)

    with pytest.raises(error, match=message):
        get_memory_usage(str(tmp_path))


def test_get_memory_usage_raises_if_the_limit_cannot_be_read(host_memory, tmp_path):
    # a directory instead of a file: it exists, but it cannot be read
    (tmp_path / "memory.max").mkdir()

    with pytest.raises(OSError):
        get_memory_usage(str(tmp_path))
