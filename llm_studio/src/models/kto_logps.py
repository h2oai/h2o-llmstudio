import torch
from torch.utils.checkpoint import checkpoint


def _selected_logps(scores, targets):
    return scores.float().log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)


def response_logps(logits, labels):
    # Chunk only response tokens to bound memory use for large vocabularies.
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    scores = logits[:, :-1][mask]
    chosen = targets[mask]
    parts = []
    for x, y in zip(scores.split(64), chosen.split(64), strict=True):
        if torch.is_grad_enabled() and x.requires_grad:
            parts.append(
                checkpoint(
                    _selected_logps, x, y, use_reentrant=False, preserve_rng_state=False
                )
            )
        else:
            parts.append(_selected_logps(x, y))
    # Restore token positions to preserve the original reduction order.
    zeros = torch.zeros_like(targets, dtype=torch.float32)
    return zeros.masked_scatter(mask, torch.cat(parts)).sum(-1)
