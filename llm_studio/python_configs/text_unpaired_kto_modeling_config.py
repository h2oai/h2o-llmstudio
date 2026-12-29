from dataclasses import dataclass, field
from typing import Any

from llm_studio.python_configs.text_causal_language_modeling_config import (
    ConfigNLPCausalLMArchitecture,
    ConfigNLPCausalLMDataset,
    ConfigNLPCausalLMPrediction,
    ConfigNLPCausalLMTraining,
)
from llm_studio.python_configs.text_causal_language_modeling_config import (
    ConfigProblemBase as CausalConfig,
)
from llm_studio.src import possible_values
from llm_studio.src.datasets.text_unpaired_kto_modeling_ds import CustomDataset
from llm_studio.src.losses.text_unpaired_kto_modeling_losses import Losses
from llm_studio.src.models.text_unpaired_kto_modeling_model import Model


@dataclass
class ConfigKTODataset(ConfigNLPCausalLMDataset):
    dataset_class: Any = CustomDataset
    prompt_column: tuple[str, ...] = ("prompt",)
    answer_column: str = "completion"
    label_column: str = "label"
    system_column: str = "None"
    parent_id_column: str = "None"
    id_column: str = "None"
    validation_size: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        self._possible_values["answer_column"] = possible_values.Columns(
            prefer_with=lambda col: (
                col in ("completion", "response", "answer", "output")
            )
        )
        self._possible_values["label_column"] = possible_values.Columns(
            prefer_with=lambda col: col in ("label", "desirable", "is_desirable")
        )
        self._order.insert("label_column", after="answer_column")
        for key in (
            "mask_prompt_labels",
            "parent_id_column",
            "id_column",
            "limit_chained_samples",
            "only_last_answer",
        ):
            self._visibility[key] = -1


@dataclass
class ConfigKTOTraining(ConfigNLPCausalLMTraining):
    loss_class: Any = Losses
    loss_function: str = "UnpairedKTOLoss"
    beta: float = 0.1
    desirable_weight: float = 1.0
    undesirable_weight: float = 1.0
    lora: bool = True
    lora_dropout: float = 0.0
    drop_last_batch: bool = False

    def __post_init__(self):
        super().__post_init__()
        self._possible_values["beta"] = possible_values.Number(
            min=0.01, step=0.01, max=2.0
        )
        self._order.insert("beta", after="learning_rate")
        for key in ("desirable_weight", "undesirable_weight"):
            self._possible_values[key] = possible_values.Number(
                min=0.01, step=0.01, max=100.0
            )
        self._order.insert("desirable_weight", after="beta")
        self._order.insert("undesirable_weight", after="desirable_weight")


@dataclass
class ConfigKTOArchitecture(ConfigNLPCausalLMArchitecture):
    model_class: Any = Model


class Metrics:
    @staticmethod
    def names():
        return ["KTO Loss"]

    @staticmethod
    def get(name):
        return kto_metric, "min", "mean"


def kto_metric(cfg, results, val_df):
    return results["kto_losses"].float().cpu().numpy()


@dataclass
class ConfigKTOPrediction(ConfigNLPCausalLMPrediction):
    metric_class: Any = Metrics
    metric: str = "KTO Loss"


@dataclass
class ConfigProblemBase(CausalConfig):
    output_directory: str = "output/text_unpaired_kto_modeling_config"
    dataset: ConfigKTODataset = field(default_factory=ConfigKTODataset)
    architecture: ConfigKTOArchitecture = field(default_factory=ConfigKTOArchitecture)
    training: ConfigKTOTraining = field(default_factory=ConfigKTOTraining)
    prediction: ConfigKTOPrediction = field(default_factory=ConfigKTOPrediction)
