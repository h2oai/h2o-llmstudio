import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from h2o_wave import Expando

from llm_studio import app


def test_serve_ignores_import_path_from_browser(monkeypatch):
    for name in [
        "is_app_blocked_while_streaming",
        "initialize_app",
        "initialize_client",
        "handle",
        "interface",
        "heap_redact",
    ]:
        monkeypatch.setattr(app, name, AsyncMock(return_value=False))
    q = SimpleNamespace(
        args=Expando(
            {
                "dataset/import/source": "Upload",
                "dataset/import/path": "/etc",
            }
        ),
        client=Expando(),
        page=MagicMock(save=AsyncMock()),
    )

    # asyncio.run would clear the current event loop that later tests rely on
    loop = asyncio.new_event_loop()
    loop.run_until_complete(app.serve(q))
    loop.close()

    assert q.client["dataset/import/source"] == "Upload"
    assert q.client["dataset/import/path"] is None
