from types import SimpleNamespace as NS

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from llm_studio.src.losses.text_unpaired_kto_modeling_losses import UnpairedKTOLoss
from llm_studio.src.models.kto_logps import response_logps
from llm_studio.src.models.text_dpo_modeling_model import get_batch_logps
from llm_studio.src.models.text_unpaired_kto_modeling_model import Model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunking(dtype):
    x = torch.randn(4, 53, 41, dtype=dtype, requires_grad=True)
    y = torch.randint(41, (4, 53))
    y[:, :30] = -100
    a, b = get_batch_logps(x.float(), y), response_logps(x, y)
    assert torch.equal(a, b)
    assert torch.equal(
        torch.autograd.grad(a.sum(), x)[0], torch.autograd.grad(b.sum(), x)[0]
    )


def test_model():
    torch.manual_seed(111)
    cfg = Qwen2Config(
        vocab_size=25,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
    )
    m = Model.__new__(Model)
    torch.nn.Module.__init__(m)
    m.backbone = get_peft_model(
        Qwen2ForCausalLM(cfg),
        LoraConfig(
            task_type="CAUSAL_LM", r=2, target_modules=["v_proj"], lora_dropout=0
        ),
    )
    m.backbone_reference = None
    m.cfg = NS(
        environment=NS(seed=42, _curr_step=1),
        architecture=NS(gradient_checkpointing=True),
        training=NS(beta=0.1, desirable_weight=1.0, undesirable_weight=1.0),
    )
    m.loss_fn = UnpairedKTOLoss(m.cfg)
    ids = torch.tensor([[0, 4, 5, 6, 2], [3, 4, 9, 7, 2]])
    lab = ids.clone()
    lab[:, :2] = -100
    batch = dict(input_ids=ids, attention_mask=ids.ne(0).long(), labels=lab)
    batch.update({"kl_" + k: v.flip(0) for k, v in batch.items()})
    batch.update(
        desirable=torch.tensor([True, False]),
        prompt_input_ids=ids[:, :2],
        prompt_attention_mask=ids[:, :2].ne(0).long(),
    )
    m.train()
    state = torch.random.get_rng_state()
    out = m(batch, padding=False)
    assert torch.equal(state, torch.random.get_rng_state())
    assert m.backbone.training and m.backbone.config.use_cache
    assert out["additional_log_kto_kl"].item() == 0
    assert not out["additional_log_kto_raw_mean"].requires_grad
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data.normal_()
    second = m(batch, padding=False)
    assert torch.isfinite(second["loss"])
    m.eval()
    assert m(batch, padding=False)["loss"] == m(batch, padding=False)["loss"]
    assert not m.backbone.training
