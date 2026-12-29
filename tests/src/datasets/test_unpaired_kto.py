import numpy as np
import pandas as pd
import pytest
import torch

from llm_studio.python_configs.text_unpaired_kto_modeling_config import (
    ConfigProblemBase,
)
from llm_studio.src.datasets.text_unpaired_kto_modeling_ds import (
    CustomDataset,
    parse_labels,
)
from llm_studio.src.utils.config_utils import load_config_yaml, save_config_yaml


@pytest.fixture
def cfg():
    return ConfigProblemBase(llm_backbone="h2oai/llama2-0b-unit-test")


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "prompt": [
                "Capital of Japan?",
                "Two plus two?",
                "Capital of Italy?",
                "Color of grass?",
            ],
            "completion": ["Tokyo", "five", "Rome", "green"],
            "label": [True, False, True, True],
        }
    )


def test_independent_feedback(rows, cfg):
    dataset = CustomDataset(rows, cfg, mode="train")
    assert len(dataset) == 4
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=4)))
    assert batch["desirable"].tolist() == rows.label.tolist()
    for idx, sample in enumerate(dataset):
        for prefix in ("", "kl_"):
            ids = sample[prefix + "input_ids"]
            targets = sample[prefix + "labels"]
            mask = targets.ne(-100)
            assert mask.any() and torch.equal(ids[mask], targets[mask])
            assert not mask[sample[prefix + "attention_mask"] == 0].any()
            reply = dataset.tokenizer.decode(
                targets[mask], skip_special_tokens=True
            ).strip()
            assert reply in rows.completion.values
            assert (reply == rows.completion[idx]) == (prefix == "")


def test_repeated_prompt_uses_another_question(rows, cfg):
    rows.loc[1, "prompt"] = rows.loc[0, "prompt"]
    for mode in ("train", "validation"):
        ds = CustomDataset(rows, cfg, mode=mode)
        for i in range(len(ds)):
            other = ds._mismatch_index(i)
            assert rows.prompt[i] != rows.prompt[other]
            if mode == "validation":
                assert other == ds._mismatch_index(i)


@pytest.mark.parametrize("label", [None, np.nan, " ", "maybe", -1, 2])
def test_reject_invalid_label(label):
    with pytest.raises(AssertionError, match="row 2"):
        parse_labels(pd.Series([True, label], name="label"))


def test_normalize_binary_labels():
    assert parse_labels(pd.Series([" True ", "false", 0, 1, 1.0, 0.0])).tolist() == [
        True,
        False,
        False,
        True,
        True,
        False,
    ]


def test_invalid_schema(rows, cfg):
    with pytest.raises(AssertionError, match="Missing KTO column"):
        CustomDataset.sanity_check(rows.drop(columns="label"), cfg)
    with pytest.raises(AssertionError, match="two"):
        CustomDataset(rows.iloc[:1], cfg)
    with pytest.raises(ValueError, match="distinct"):
        CustomDataset(rows.assign(prompt="same"), cfg)
    with pytest.raises(AssertionError, match="blank"):
        CustomDataset.sanity_check(rows.assign(completion=" "), cfg)
    cfg.dataset.label_column = "completion"
    with pytest.raises(AssertionError, match="separate"):
        CustomDataset.sanity_check(rows, cfg)


def test_config_round_trip(tmp_path, cfg):
    cfg.dataset.label_column = "feedback"
    cfg.training.desirable_weight = 1.5
    path = str(tmp_path / "cfg.yaml")
    save_config_yaml(path, cfg)
    restored = load_config_yaml(path)
    assert restored.dataset.dataset_class is CustomDataset
    assert restored.dataset.label_column == "feedback"
    assert restored.training.desirable_weight == 1.5
    assert restored.training.loss_function == "UnpairedKTOLoss"
    assert restored.prediction.metric == "KTO Loss"
