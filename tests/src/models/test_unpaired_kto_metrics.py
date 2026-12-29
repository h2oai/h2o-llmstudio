from types import SimpleNamespace

import pytest
import torch

from llm_studio.src.losses.text_unpaired_kto_modeling_losses import UnpairedKTOLoss
from llm_studio.src.models.text_unpaired_kto_modeling_model import training_metrics


def test_rewards_and_gradient_direction():
    cfg = SimpleNamespace(
        training=SimpleNamespace(beta=0.5, desirable_weight=1.0, undesirable_weight=1.0)
    )
    policy = torch.tensor([-2.0, -6.0, -5.0], requires_grad=True)
    ref = torch.tensor([-4.0, -4.0, -5.0], requires_grad=True)
    labels = torch.tensor([True, False, True])
    mismatch = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    losses, kl, margin = UnpairedKTOLoss(cfg)(policy, ref, mismatch, labels)
    logs = training_metrics(policy, ref, labels, margin, cfg.training.beta)
    assert kl.item() == 1
    assert logs["additional_log_desirable_reward"].item() == pytest.approx(0.5)
    assert logs["additional_log_undesirable_reward"].item() == pytest.approx(-1)
    assert logs["additional_log_signed_margin"].item() == pytest.approx(0.5)
    assert not any(value.requires_grad for value in logs.values())
    losses.mean().backward()
    assert policy.grad.sign().tolist() == [-1, 1, -1]
    assert ref.grad is None and mismatch.grad is None


@pytest.mark.parametrize("positive", [True, False])
def test_microbatch_without_other_label(positive):
    values = torch.zeros(1)
    logs = training_metrics(values, values, torch.tensor([positive]), values, 0.1)
    key = "desirable" if positive else "undesirable"
    assert set(logs) == {
        f"additional_log_{key}_reward",
        "additional_log_signed_margin",
    }
    assert logs[f"additional_log_{key}_reward"].item() == 0
