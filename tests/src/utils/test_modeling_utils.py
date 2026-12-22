import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers

from llm_studio.python_configs.text_causal_language_modeling_config import (
    ConfigProblemBase,
)
from llm_studio.src.utils.modeling_utils import (
    _load_model_weights,
    check_disk_space,
    create_nlp_backbone,
    generate,
    load_checkpoint,
    prepare_lora,
    save_checkpoint,
    update_backbone_config,
    unwrap_model,
)


def test_unwrap_model():
    # Create a dummy model
    model = torch.nn.Linear(10, 10)

    # Wrap it in DataParallel
    wrapped_model = torch.nn.DataParallel(model)
    assert wrapped_model != model
    assert isinstance(wrapped_model, torch.nn.DataParallel)

    # Test unwrapping
    unwrapped = unwrap_model(wrapped_model)
    assert unwrapped == model
    assert not isinstance(unwrapped, torch.nn.DataParallel)


@pytest.mark.parametrize(
    "dtype",
    [
        (torch.float32),
        (torch.float16),
        (torch.bfloat16),
        (torch.int8),
        (torch.uint8),
        (torch.int16),
    ],
)
@pytest.mark.parametrize(
    "free_space,should_raise",
    [
        (1e12, False),  # Plenty of space
        (1, True),  # Not enough space
    ],
)
def test_check_disk_space(free_space, dtype, should_raise):
    # Mock model and shutil
    model = MagicMock()
    model.parameters.return_value = [torch.ones(1000, 1000, dtype=dtype)]

    with patch("shutil.disk_usage", return_value=(0, 0, free_space)):
        if should_raise:
            with pytest.raises(ValueError):
                check_disk_space(model, "/dummy/path")
        else:
            check_disk_space(model, "/dummy/path")  # Should not raise


class DummyModel(torch.nn.Module):
    def __init__(self, use_classification_head=True):
        super(DummyModel, self).__init__()
        self.backbone = torch.nn.Linear(10, 10)
        if use_classification_head:
            self.classification_head = torch.nn.Linear(10, 10)


@pytest.mark.parametrize("use_classification_head", [True, False])
def test_save_checkpoint(use_classification_head):
    model = DummyModel(use_classification_head)
    cfg = MagicMock()
    cfg.environment.use_deepspeed = False
    cfg.environment._local_rank = 0
    cfg.training.lora = False

    with tempfile.TemporaryDirectory() as tmpdir:
        save_checkpoint(model, tmpdir, cfg)
        assert os.path.exists(os.path.join(tmpdir, "checkpoint.pth"))
        if use_classification_head:
            assert os.path.exists(os.path.join(tmpdir, "classification_head.pth"))
        else:
            assert not os.path.exists(os.path.join(tmpdir, "classification_head.pth"))


def test_load_checkpoint():
    model = DummyModel()
    cfg = MagicMock()
    cfg.architecture.pretrained_weights = "dummy_weights.pth"
    cfg.environment.use_deepspeed = False
    cfg.environment._local_rank = 0

    # Mock torch.load
    dummy_state_dict = {"model": model.state_dict()}
    with patch("torch.load", return_value=dummy_state_dict):
        load_checkpoint(cfg, model, strict=True)


def test_load_checkpoint_mismatch():
    model = DummyModel(use_classification_head=True)
    model_no_classification_head = DummyModel(use_classification_head=False)
    cfg = MagicMock()
    cfg.architecture.pretrained_weights = "dummy_weights.pth"
    cfg.environment.use_deepspeed = False
    cfg.environment._local_rank = 0

    # Mock torch.load
    dummy_state_dict = {"model": model_no_classification_head.state_dict()}
    with patch("torch.load", return_value=dummy_state_dict):
        with pytest.raises(RuntimeError):
            load_checkpoint(cfg, model, strict=True)
        load_checkpoint(cfg, model, strict=False)


def test_load_transformers_4_gpt_neox_checkpoint_key():
    model = torch.nn.Module()
    model.backbone = torch.nn.Module()
    model.backbone.lm_head = torch.nn.Linear(2, 2, bias=False)
    expected = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    legacy_weights = {"module.backbone.embed_out.weight": expected}
    cfg = SimpleNamespace(
        architecture=SimpleNamespace(backbone_dtype="float32"),
        environment=SimpleNamespace(_device=torch.device("cpu")),
    )

    _load_model_weights(model, legacy_weights, strict=True, cfg=cfg)

    assert torch.equal(model.backbone.lm_head.weight, expected)


def test_update_backbone_config_handles_missing_special_token_attributes():
    config = SimpleNamespace(eos_token_id=7, pad_token_id=8)
    tokenizer = SimpleNamespace(eos_token_id=1, pad_token_id=0, bos_token_id=2)
    cfg = SimpleNamespace(
        llm_backbone="t5-small",
        architecture=SimpleNamespace(intermediate_dropout=0),
        environment=SimpleNamespace(_device=torch.device("cpu")),
        training=SimpleNamespace(lora=False),
    )

    with patch(
        "llm_studio.src.utils.modeling_utils.get_tokenizer",
        return_value=tokenizer,
    ):
        update_backbone_config(config, cfg)

    assert config.eos_token_id == tokenizer.eos_token_id
    assert config.pad_token_id == tokenizer.pad_token_id
    assert not hasattr(config, "bos_token_id")


@pytest.mark.parametrize(
    "family, config_kwargs",
    [
        # ids on text_config, eos_token_id repeated on the top level
        ("Gemma4", {"eos_token_id": [1, 106]}),
        # ids on the top level and on the decoder, which is its text config
        ("T5Gemma", {}),
    ],
)
def test_update_backbone_config_syncs_token_ids_of_composite_configs(
    family, config_kwargs
):
    config = getattr(transformers, f"{family}Config")(**config_kwargs)
    tokenizer = SimpleNamespace(eos_token_id=5, pad_token_id=6, bos_token_id=7)
    cfg = SimpleNamespace(
        llm_backbone="google/gemma-4-31B-it",
        architecture=SimpleNamespace(intermediate_dropout=0),
        environment=SimpleNamespace(_device=torch.device("cpu")),
        training=SimpleNamespace(lora=False),
    )

    with patch(
        "llm_studio.src.utils.modeling_utils.get_tokenizer",
        return_value=tokenizer,
    ):
        update_backbone_config(config, cfg)

    assert config.eos_token_id == tokenizer.eos_token_id
    text_config = config.get_text_config()
    assert text_config.eos_token_id == tokenizer.eos_token_id
    assert text_config.pad_token_id == tokenizer.pad_token_id
    assert text_config.bos_token_id == tokenizer.bos_token_id


# The tiny tokenizer has more tokens than the tiny models, so embeddings get resized.
TINY_WORDS = ["<unk>", "<s>", "</s>", "<pad>"] + [f"w{i}" for i in range(16)]
TINY_TEXT_CONFIG = dict(
    vocab_size=16,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
)
# Composite (vision + text) models keep vocab_size and token ids on their text config.
TINY_COMPOSITE_CONFIGS = {
    "Qwen3_5": dict(
        # the linear attention layer contains a depthwise Conv1d
        text_config=dict(
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_key_head_dim=4,
            linear_num_value_heads=2,
            linear_value_head_dim=4,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
        ),
    ),
    "Gemma3": dict(
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=28,
            patch_size=14,
        ),
        mm_tokens_per_image=4,
    ),
    "Gemma4": dict(
        # per-layer embeddings (E2B, E4B) share the vocabulary and get resized too
        text_config=dict(vocab_size_per_layer_input=16, hidden_size_per_layer_input=8),
        # the vision tower uses Gemma4ClippableLinear, a wrapper around nn.Linear
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=8,
            patch_size=14,
        ),
        audio_config=None,
        # the released checkpoints also list EOS ids on the top level
        eos_token_id=[1, 106],
    ),
}


def save_tiny_backbone(family: str, path) -> torch.nn.Module:
    """Saves a tiny random model and its tokenizer to `path`, without downloads."""
    tokenizer = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(TINY_WORDS)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    ).save_pretrained(path)

    torch.manual_seed(0)
    if family == "Llama":
        model = transformers.LlamaForCausalLM(
            transformers.LlamaConfig(**TINY_TEXT_CONFIG)
        )
    else:
        kwargs = dict(TINY_COMPOSITE_CONFIGS[family])
        kwargs["text_config"] = TINY_TEXT_CONFIG | kwargs.get("text_config", {})
        config = getattr(transformers, f"{family}Config")(**kwargs)
        model = getattr(transformers, f"{family}ForConditionalGeneration")(config)
    model.save_pretrained(path)
    return model


def get_tiny_backbone_cfg(path) -> ConfigProblemBase:
    cfg = ConfigProblemBase(llm_backbone=str(path))
    cfg.architecture.backbone_dtype = "float32"
    cfg.environment.gpus = tuple()
    return cfg


@pytest.mark.parametrize("family", ["Llama", "Qwen3_5", "Gemma3", "Gemma4"])
def test_create_nlp_backbone_with_added_tokens(family, tmp_path):
    saved_model = save_tiny_backbone(family, tmp_path)

    backbone, backbone_config = create_nlp_backbone(
        get_tiny_backbone_cfg(tmp_path),
        model_class=transformers.AutoModelForCausalLM,
    )

    # classification and regression heads are sized from the returned vocab_size
    assert backbone_config.vocab_size == len(TINY_WORDS)
    input_ids = torch.tensor([[1, len(TINY_WORDS) - 1]])
    assert backbone(input_ids=input_ids).logits.shape[-1] == len(TINY_WORDS)

    # generation has to stop and pad on the tokens of the tokenizer
    assert backbone.generation_config.bos_token_id == TINY_WORDS.index("<s>")
    assert backbone.generation_config.eos_token_id == TINY_WORDS.index("</s>")
    assert backbone.generation_config.pad_token_id == TINY_WORDS.index("<pad>")

    # All pretrained weights must arrive, also those that composite checkpoints
    # prefix with "language_model.". Resizing only appends rows to the embeddings.
    saved_weights = {
        name.replace("language_model.", ""): param
        for name, param in saved_model.named_parameters()
    }
    for name, param in backbone.named_parameters():
        saved = saved_weights[name.replace("language_model.", "")]
        assert torch.equal(param[: len(saved)], saved), name


@pytest.mark.parametrize(
    "family, lora_target_modules, lora_r",
    [
        ("Llama", "", 4),
        ("Qwen3_5", "", 4),
        # PEFT accepts the depthwise Conv1d with this rank, but cannot merge it
        ("Qwen3_5", "", 24),
        ("Gemma3", "", 4),
        ("Gemma4", "", 4),
        ("Gemma4", "q_proj,v_proj", 4),
    ],
)
def test_prepare_lora(family, lora_target_modules, lora_r, tmp_path):
    save_tiny_backbone(family, tmp_path)
    cfg = get_tiny_backbone_cfg(tmp_path)
    cfg.training.lora_target_modules = lora_target_modules
    cfg.training.lora_r = lora_r
    backbone, _ = create_nlp_backbone(
        cfg, model_class=transformers.AutoModelForCausalLM
    )
    names = {module: name for name, module in backbone.named_modules()}
    # get_decoder() is the language model of composite backbones
    text_linear_layers = [
        module
        for module in backbone.get_decoder().modules()
        if isinstance(module, torch.nn.Linear)
    ]

    backbone = prepare_lora(cfg, backbone)

    # exactly the targeted linear layers that see text are adapted, so no vision
    # layers and no depthwise Conv1d
    targets = backbone.peft_config["default"].target_modules
    expected = {m for m in text_linear_layers if names[m].split(".")[-1] in targets}
    adapted = {m.base_layer for m in backbone.modules() if hasattr(m, "lora_A")}
    assert expected and adapted == expected

    # DistributedDataParallel fails on trainable parameters without a gradient
    input_ids = torch.tensor([[1, 4, 5, 2]])
    backbone(input_ids=input_ids, labels=input_ids).loss.backward()
    assert all(p.grad is not None for p in backbone.parameters() if p.requires_grad)

    # publishing to Hugging Face merges the adapters into the backbone
    backbone.merge_and_unload()


@pytest.mark.parametrize("family", ["Llama", "Qwen3_5", "Gemma3", "Gemma4"])
@pytest.mark.parametrize("lora", [False, True])
def test_trainable_weights_get_gradients(family, lora, tmp_path):
    save_tiny_backbone(family, tmp_path)
    cfg = get_tiny_backbone_cfg(tmp_path)
    cfg.training.lora = lora
    # matched by name, so this also names the norms of the vision tower
    cfg.training.lora_unfreeze_layers = ("norm",)

    backbone, _ = create_nlp_backbone(
        cfg, model_class=transformers.AutoModelForCausalLM
    )
    if lora:
        backbone = prepare_lora(cfg, backbone)

    # DistributedDataParallel fails on trainable parameters without a gradient
    input_ids = torch.tensor([[1, 4, 5, 2]])
    backbone(input_ids=input_ids, labels=input_ids).loss.backward()
    assert all(p.grad is not None for p in backbone.parameters() if p.requires_grad)


class OldCacheNameLlama(transformers.LlamaForCausalLM):
    """Mimics remote code written before Transformers 5.24 renamed the KV cache."""

    def forward(self, input_ids=None, past_key_values=None, **kwargs):
        kwargs.pop("cache", None)
        return super().forward(input_ids=input_ids, cache=past_key_values, **kwargs)


@pytest.mark.parametrize("lora", [False, True])
def test_generate_with_old_cache_name(lora, tmp_path):
    save_tiny_backbone("Llama", tmp_path)
    cfg = get_tiny_backbone_cfg(tmp_path)
    cfg.prediction.min_length_inference = cfg.prediction.max_length_inference = 12
    input_ids = torch.tensor([[1, 4, 5, 2, 5, 4]])
    batch = {
        "prompt_input_ids": input_ids,
        "prompt_attention_mask": torch.ones_like(input_ids),
    }

    outputs = []
    for model_class in (transformers.LlamaForCausalLM, OldCacheNameLlama):
        backbone, _ = create_nlp_backbone(cfg, model_class=model_class)
        if lora:
            backbone = prepare_lora(cfg, backbone)
        outputs.append(generate(backbone.eval(), batch, cfg, streamer=None))

    assert torch.equal(*outputs)


def test_create_nlp_backbone_does_not_load_hub_kernels(tmp_path):
    save_tiny_backbone("Llama", tmp_path)
    backbone, _ = create_nlp_backbone(
        get_tiny_backbone_cfg(tmp_path),
        model_class=transformers.AutoModelForCausalLM,
    )
    assert not backbone.use_kernels
