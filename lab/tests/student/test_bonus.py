from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unicodedata

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    extract_profile_updates,
    extract_profile_updates_with_confidence,
    filter_updates_by_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _make_config(tmp_path: Path, confidence_threshold: float = 0.7):
    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=200,
        compact_keep_messages=2,
        confidence_threshold=confidence_threshold,
        live_mode=False,
    )


def test_b1_confidence_threshold_filters_hedged_facts(tmp_path: Path) -> None:
    """B1: verify hedged facts (low confidence) are blocked when threshold=0.7, vs accepted at threshold=0.0."""

    hedged_msg = "Có lẽ mình sẽ sống ở Huế, chắc là làm product manager."
    certain_msg = "Mình tên là Minh Quân. Mình đang sống ở Đà Nẵng."

    scored_hedged = extract_profile_updates_with_confidence(hedged_msg)
    assert scored_hedged["location"][1] < 0.7
    assert filter_updates_by_confidence(scored_hedged, 0.7) == {}
    assert "location" in extract_profile_updates(hedged_msg)

    # Before/after on AdvancedAgent
    low_thresh_agent = AdvancedAgent(_make_config(tmp_path / "low", 0.0), force_offline=True)
    low_thresh_agent.reply("u1", "t1", hedged_msg)
    assert "huế" in _norm(low_thresh_agent.profile_store.read_text("u1"))

    high_thresh_agent = AdvancedAgent(_make_config(tmp_path / "high", 0.7), force_offline=True)
    high_thresh_agent.reply("u1", "t1", certain_msg)
    high_thresh_agent.reply("u1", "t1", hedged_msg)
    profile = _norm(high_thresh_agent.profile_store.read_text("u1"))
    assert "minh quân" in profile and "đà nẵng" in profile
    assert "huế" not in profile and "product manager" not in profile


def test_b2_controlled_memory_decay_expires_stale_preferences(tmp_path: Path) -> None:
    """B2: verify non-protected volatile keys expire after ttl_turns while protected `name` and refreshed keys survive."""

    agent = AdvancedAgent(_make_config(tmp_path / "decay"), force_offline=True)
    agent.enable_memory_decay(ttl_turns=3)
    control = AdvancedAgent(_make_config(tmp_path / "control"), force_offline=True)

    messages = (
        "Mình tên là Lan Anh. Mình ở Huế. Đồ uống yêu thích là trà đào.",
        "Mình vẫn đang sống ở Huế.",
        "Hôm nay trời nắng đẹp.",
        "Mình đang đọc tài liệu.",
    )
    for message in messages:
        agent.reply("u_decay", "t1", message)
        control.reply("u_decay", "t1", message)

    facts = agent.profile_store.facts("u_decay")
    assert facts.get("name") == "Lan Anh"
    assert facts.get("location") == "Huế"
    assert "favorite_drink" not in facts
    prompt = "Đồ uống yêu thích của mình là gì?"
    assert "trà đào" in _norm(control.reply("u_decay", "fresh", prompt)["response"])
    assert "trà đào" not in _norm(agent.reply("u_decay", "fresh", prompt)["response"])
    assert "trà đào" not in _norm(agent.reply("u_decay", "t1", prompt)["response"])


def test_b3_live_path_sends_compacted_context_without_network(tmp_path: Path) -> None:
    class ModelStub:
        def __init__(self):
            self.calls = []

        def invoke(self, payload):
            self.calls.append(payload["messages"])
            return {"messages": [SimpleNamespace(type="ai", content="Phản hồi thử", usage_metadata={"input_tokens": 123})]}

    config = replace(_make_config(tmp_path), compact_keep_messages=3, compact_threshold_tokens=80)
    agent = AdvancedAgent(config)
    model = ModelStub()
    agent.langchain_agent = model
    agent.reply("first", "shared", "Mình tên là Minh Quân.")
    agent.reply("first", "shared", "Nội dung dài để kiểm tra compact. " * 40)
    question = "Mình tên gì?"
    reply = agent.reply("first", "shared", question)

    messages = model.calls[-1]
    assert len(messages) <= 3
    assert any(msg["role"] == "assistant" for msg in messages[:-1])
    prompt = messages[-1]["content"]
    assert "[Hồ sơ User.md]" in prompt and "Minh Quân" in prompt
    assert "[Tóm tắt hội thoại trước]" in prompt
    assert prompt.count(question) == 1
    assert reply == {"response": "Phản hồi thử", "prompt_tokens": 123, "mode": "live"}

    agent.reply("second", "shared", question)
    assert len(model.calls[-1]) == 1
    assert "Minh Quân" not in model.calls[-1][0]["content"]
