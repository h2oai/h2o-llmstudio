from types import SimpleNamespace

import pytest

from llm_studio.app_utils.utils import s3_file_options, start_process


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
