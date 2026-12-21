from unittest.mock import MagicMock

import torch
from accelerate.utils import compute_module_sizes
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from llm_studio.app_utils.sections.chat import load_cfg_model_tokenizer

CHAT = "llm_studio.app_utils.sections.chat"


def test_cpu_shard_keeps_lora_layers_on_one_device(mocker):
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
    )
    model = torch.nn.Module()
    model.backbone = get_peft_model(
        LlamaForCausalLM(config), LoraConfig(r=64, target_modules=["up_proj"])
    )
    max_memory = {"cpu": compute_module_sizes(model)[""] // 2, "disk": 10**9}

    cfg = MagicMock()
    cfg.architecture.model_class.return_value = model
    mocker.patch(f"{CHAT}.load_config_yaml", return_value=cfg)
    mocker.patch(f"{CHAT}.get_tokenizer")
    mocker.patch(f"{CHAT}.load_checkpoint")
    mocker.patch(f"{CHAT}.get_balanced_memory", return_value=max_memory)
    dispatch = mocker.patch(f"{CHAT}.dispatch_model", return_value=model)

    load_cfg_model_tokenizer("experiment", merge=True, device="cpu_shard")

    device_map = dispatch.call_args.kwargs["device_map"]
    assert set(device_map.values()) == {"cpu", "disk"}
    assert not [name for name in device_map if "lora_" in name]
