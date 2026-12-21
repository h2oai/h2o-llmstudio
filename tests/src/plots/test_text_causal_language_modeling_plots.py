import pandas as pd
import pytest
import torch

from llm_studio.python_configs.text_causal_language_modeling_config import (
    ConfigNLPCausalLMDataset,
    ConfigProblemBase,
)
from llm_studio.src.plots.text_causal_language_modeling_plots import (
    create_batch_prediction_df,
    plot_validation_predictions,
)

PAYLOAD = "<img src=x onerror=alert(1)>"


def _val_df_and_cfg(tmp_path, num_samples):
    val_df = pd.DataFrame(
        {
            "prompt": [f"prompt {i}" for i in range(num_samples)],
            "answer": [f"answer {i}" for i in range(num_samples)],
        }
    )
    cfg = ConfigProblemBase(
        output_directory=str(tmp_path),
        dataset=ConfigNLPCausalLMDataset(
            prompt_column=("prompt",),
            answer_column="answer",
            parent_id_column="None",
            system_column="None",
        ),
    )
    return val_df, cfg


@pytest.mark.parametrize("num_samples", [10, 1000])
def test_plot_validation_predictions_stores_num_samples(tmp_path, num_samples):
    val_df, cfg = _val_df_and_cfg(tmp_path, num_samples)
    val_outputs = {"predicted_text": [f"pred {i}" for i in range(num_samples)]}

    plot = plot_validation_predictions(val_outputs, cfg, val_df, "validation")

    df = pd.read_parquet(plot.data)
    assert len(df) == min(num_samples, 900)
    assert df.attrs["num_samples"] == num_samples


@pytest.mark.parametrize("num_samples", [10, 1000])
def test_plot_validation_predictions_escapes_explanations(tmp_path, num_samples):
    val_df, cfg = _val_df_and_cfg(tmp_path, num_samples)
    val_outputs = {
        "predicted_text": [f"pred {i}" for i in range(num_samples)],
        "metrics": [i % 7 for i in range(num_samples)],
        "explanations": [f"{PAYLOAD} pred {i}" for i in range(num_samples)],
    }

    plot = plot_validation_predictions(val_outputs, cfg, val_df, "validation")

    df = pd.read_parquet(plot.data)
    assert len(df) == min(num_samples, 900)
    assert not df["Explanation"].str.contains("<img").any()
    assert (
        df["Explanation"].str.split().str[-1]
        == df["Predicted Text"].str.split().str[-1]
    ).all()


class _Tokenizer:
    pad_token = "<pad>"

    def decode(self, ids, skip_special_tokens):
        return f"{PAYLOAD} {len(ids)}"

    def convert_ids_to_tokens(self, ids):
        return [str(i) for i in ids]


def test_create_batch_prediction_df_escapes_text():
    ids = torch.arange(6).reshape(2, 3)
    batch = {"prompt_input_ids": ids, "input_ids": ids, "labels": ids}

    df = create_batch_prediction_df(batch, _Tokenizer())

    assert set(df["Field"]) == {"Prompt Text", "Answer Text", "Tokenized Text"}
    text = df[df["Field"] != "Tokenized Text"]["Content"]
    assert not text.str.contains("<img").any()
