"""Hive AI reply parsing. No network."""
import asyncio
from types import SimpleNamespace

import pytest

from lily.detection import deepfake


@pytest.mark.parametrize(("classes", "score", "flagged"), [
    ([{"class": "ai_generated_audio", "value": 0.91}], 0.91, True),
    ([{"class": "ai_generated_audio", "value": 0.02}], 0.02, False),
    ([{"class": "something_else", "value": 0.99}], None, False),  # unknown, not "clean"
    ([], None, False),
])
def test_reply_parsing(monkeypatch, classes, score, flagged):
    async def post(*args, **kwargs):
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"output": [{"classes": classes}]})

    monkeypatch.setattr(deepfake.settings, "hive_api_secret", "test")
    monkeypatch.setattr(deepfake, "_get_http", lambda: SimpleNamespace(post=post))
    assert asyncio.run(deepfake.check_deepfake(b"\xff" * 80)) == {"score": score, "is_deepfake": flagged}
