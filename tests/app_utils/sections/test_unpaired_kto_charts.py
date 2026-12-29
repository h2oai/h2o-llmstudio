import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest
from h2o_wave import Expando

from llm_studio.app_utils.sections.common import meta
from llm_studio.app_utils.sections.experiment import charts_tab
from llm_studio.app_utils.unpaired_kto_charts import KTO_CHARTS, KTO_CONFIG, chart_view
from llm_studio.app_utils.utils import get_problem_types


def series(*values):
    return {"steps": list(range(len(values))), "values": list(values)}


def sample():
    return {
        "meta": {"lr": series(0.0001, 0.0002)},
        "train": {
            "loss": series(0.5, 0.4),
            "desirable_reward": series(0.0, 0.1),
            "undesirable_reward": series(None, -0.1),
            "signed_margin": series(0.0, 0.1),
            "kto_kl": series(0.0, 0.05),
        },
        "validation": {
            "loss": series(0.6),
            "KTO Loss": series(0.5),
            "signed_margin": series(0.0),
            "kto_kl": series(0.0),
        },
    }


def render(*charts):
    q = SimpleNamespace(client=Expando(), app=Expando(), page={})
    q.app.script_sources = []
    q.client.delete_cards = set()
    q.client.chart_plot_max_points = 100
    q.client.mode_curr = (
        "experiment/display/charts" if len(charts) == 1 else "experiment/compare/charts"
    )

    async def run():
        await meta(q)
        await charts_tab(q, charts, [f"run{i}" for i in range(len(charts))])
        await meta(q)

    # Preserve the current event loop used by subsequent integration tests.
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(run())
    finally:
        loop.close()
    cards = [q.page[name] for name in q.client.delete_cards]
    for layout in q.page["meta"].layouts:
        rows = layout.zones[1].zones[1].zones[1:-1]
        boxes = {box.name for row in rows for box in row.zones}
        assert len({card.box for card in cards}) == len(cards)
        assert all(card.box in boxes for card in cards)
    return {card.items[0].text.content: card for card in cards}


def test_unpaired_chart_cards():
    assert dict(get_problem_types())[KTO_CONFIG] == "Unpaired KTO Modeling"
    raw = sample()
    original = deepcopy(raw)
    view = chart_view(raw, KTO_CONFIG)
    assert view["kto"]["validation_loss"] == series(0.5)
    assert view["kto"]["undesirable_reward"] == {"steps": [1], "values": [-0.1]}
    assert set(render(view)) == {"LEARNING RATE"} | {
        title for title, _ in KTO_CHARTS.values()
    }
    assert raw == original


@pytest.mark.parametrize(
    "task,loss",
    [
        ("text_causal_language_modeling_config", "CrossEntropy"),
        ("text_dpo_modeling_config", "DPOLoss"),
        ("text_dpo_modeling_config", "KTOPairLoss"),
    ],
)
def test_no_kto_cards_in_other_modes(task, loss):
    raw = sample()
    raw["cfg"] = {"loss_function": loss}
    raw["validation"]["Perplexity"] = series(4.0)
    assert set(render(chart_view(raw, task))) == {
        "LEARNING RATE",
        "TRAIN BATCH LOSS",
        "VALIDATION BATCH LOSS",
        "VALIDATION PERPLEXITY",
    }


def test_mixed_comparison():
    other = chart_view(sample(), "text_dpo_modeling_config")
    kto = chart_view(sample(), KTO_CONFIG)
    cards = render(other, kto)
    assert len(cards) == 9
    assert "TRAIN BATCH LOSS" in cards and "Train KTO Loss" in cards
    assert "kto" not in other and "train" not in kto


def test_old_and_incomplete_logs():
    raw = sample()
    raw["train"].pop("desirable_reward")
    raw["train"]["undesirable_reward"] = series(None, float("nan"))
    raw["validation"].pop("KTO Loss")
    view = chart_view(raw, KTO_CONFIG)
    assert view["kto"]["validation_loss"] == series(0.6)
    assert set(render(view)) == {
        "LEARNING RATE",
        "Train KTO Loss",
        "Validation KTO Loss",
        "KL Estimate",
        "Signed Margin",
    }
    assert not render(chart_view({}, KTO_CONFIG))
