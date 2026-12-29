from contextlib import contextmanager

import torch
import torch.distributed as dist

from llm_studio.src.models.kto_logps import response_logps
from llm_studio.src.models.text_dpo_modeling_model import Model as PreferenceModel
from llm_studio.src.utils.data_utils import batch_padding
from llm_studio.src.utils.modeling_utils import forward


@torch.no_grad()
def training_metrics(policy, reference, labels, margin, beta):
    # Report rewards before subtracting the KL baseline.
    rewards = beta * (policy.float() - reference.float())
    signed = torch.where(labels, margin, -margin)
    # Reduce sums and counts so ranks with fewer examples have less weight.
    stats = torch.stack(
        (
            rewards.masked_fill(~labels, 0).sum(),
            rewards.masked_fill(labels, 0).sum(),
            labels.float().sum(),
            (~labels).float().sum(),
            signed.sum(),
        )
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats)
    pos, neg, n_pos, n_neg, total = stats.unbind()
    metrics = {"additional_log_signed_margin": total / (n_pos + n_neg)}
    # Omit the point if this batch contains no examples of the given class.
    if n_pos > 0:
        metrics["additional_log_desirable_reward"] = pos / n_pos
    if n_neg > 0:
        metrics["additional_log_undesirable_reward"] = neg / n_neg
    return metrics


class Model(PreferenceModel):
    """Reuse the DPO backbone, frozen reference or disabled LoRA, and generation."""

    @contextmanager
    def _reference(self):
        if self.backbone_reference is not None:
            self.backbone_reference.eval()
            yield self.backbone_reference
        else:
            training = self.backbone.training
            try:
                self.backbone.eval()
                with self.backbone.disable_adapter():
                    yield self.backbone
            finally:
                self.backbone.train(training)

    def _logps(self, model, batch, prefix):
        logits = forward(
            model,
            input_ids=batch[prefix + "input_ids"],
            attention_mask=batch[prefix + "attention_mask"],
        ).logits
        return response_logps(logits, batch[prefix + "labels"])

    def forward(self, batch, padding=True):
        batch = dict(batch)
        if padding:
            for prefix in ("", "kl_"):
                batch = batch_padding(
                    self.cfg,
                    batch,
                    self.training,
                    mask_key=prefix + "attention_mask",
                    pad_keys=[
                        prefix + k for k in ("input_ids", "attention_mask", "labels")
                    ],
                )
        cache = self.backbone.config.use_cache
        if self.cfg.architecture.gradient_checkpointing:
            self.backbone.config.use_cache = False
        try:
            # Release reference and mismatched logits before recording gradients.
            with torch.no_grad():
                with self._reference() as reference:
                    ref = self._logps(reference, batch, "")
                    kl_ref = self._logps(reference, batch, "kl_")
                kl_ratios = self._logps(self.backbone, batch, "kl_") - kl_ref
            policy = self._logps(self.backbone, batch, "")
            labels = batch["desirable"]
            losses, kl, margin = self.loss_fn(policy, ref, kl_ratios, labels)
            output = {
                "loss": losses.mean(),
                "kto_losses": losses.detach(),
                "kto_margin": margin,
                "additional_log_kto_kl": kl,
            }
            if self.training:
                # Log raw means to distinguish clipped values from zeros.
                output["additional_log_kto_raw_mean"] = kl_ratios.float().mean()
                output.update(
                    training_metrics(policy, ref, labels, margin, self.loss_fn.beta)
                )
            else:
                output["additional_log_signed_margin"] = torch.where(
                    labels, margin, -margin
                ).mean()
            return output
        finally:
            self.backbone.config.use_cache = cache
