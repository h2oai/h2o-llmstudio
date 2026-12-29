"""Chart definitions for unpaired KTO experiments."""

from math import isfinite

KTO_CONFIG = "text_unpaired_kto_modeling_config"

# Keep a stable order and show each loss only once.
KTO_CHARTS = {
    "train_loss": ("Train KTO Loss", "Mean weighted KTO loss for this batch."),
    "validation_loss": (
        "Validation KTO Loss",
        "Mean weighted KTO loss over all validation examples.",
    ),
    "kto_kl": ("KL Estimate", "Non-negative baseline from mismatched responses."),
    "desirable_reward": (
        "Desirable Reward",
        "Mean beta-scaled log probability ratio for desirable responses.",
    ),
    "undesirable_reward": (
        "Undesirable Reward",
        "Mean beta-scaled log probability ratio for undesirable responses.",
    ),
    "signed_margin": (
        "Signed Margin",
        "Mean signed, beta-scaled log ratio relative to the KL baseline. "
        "Positive values indicate movement in the preferred direction.",
    ),
}


def _valid_points(series):
    # Preserve step numbers, skipping missing observations.
    pairs = [
        (step, value)
        for step, value in zip(series.get("steps", []), series.get("values", []))
        if step is not None and value is not None and isfinite(step) and isfinite(value)
    ]
    return {"steps": [s for s, _ in pairs], "values": [v for _, v in pairs]}


def chart_view(charts, config_file):
    """Build a separate view so comparisons never rewrite the experiment cache."""
    view = {key: dict(charts.get(key, {})) for key in ("meta", "train", "validation")}
    train, validation = view["train"], view["validation"]
    # Filter by experiment type even in mixed comparisons.
    if config_file != KTO_CONFIG:
        for key in (*KTO_CHARTS, "KTO Loss"):
            train.pop(key, None)
            validation.pop(key, None)
        return view

    # Prefer the per-example metric when available.
    val_loss = _valid_points(validation.get("KTO Loss", {}))
    if not val_loss["values"]:
        val_loss = _valid_points(validation.get("loss", {}))
    kto = {
        "train_loss": _valid_points(train.get("loss", {})),
        "validation_loss": val_loss,
    }
    for key in ("kto_kl", "desirable_reward", "undesirable_reward", "signed_margin"):
        kto[key] = _valid_points(train.get(key, {}))
    return {
        "meta": view["meta"],
        "kto": {key: series for key, series in kto.items() if series["values"]},
    }
