from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_from_thread_messages(messages: list[dict[str, str]], message: str) -> str:
    """Generate a deterministic offline reply using only the current thread history."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "user":
            facts.update(extract_profile_updates(msg.get("content", "")))

    low = normalize_text(message).casefold()
    is_question = "?" in low or any(
        cue in low
        for cue in (
            "tên gì",
            "tên là gì",
            "ở đâu",
            "sống ở",
            "nghề gì",
            "làm nghề",
            "thích gì",
            "đồ uống",
            "món ăn",
            "thú cưng",
            "nuôi gì",
            "style",
            "phải không",
            "đúng không",
        )
    )

    if not is_question:
        return "Mình đã ghi nhận thông tin này trong phiên trò chuyện hiện tại."

    matched: list[str] = []
    if any(k in low for k in ("tên", "gọi mình")) and "name" in facts:
        matched.append(f"Tên bạn là {facts['name']}")
    if any(k in low for k in ("ở đâu", "sống ở", "nơi ở", "địa điểm", "thành phố")) and "location" in facts:
        matched.append(f"Bạn đang ở {facts['location']}")
    if any(k in low for k in ("nghề", "công việc", "làm gì")) and "profession" in facts:
        matched.append(f"Nghề nghiệp của bạn là {facts['profession']}")
    if any(k in low for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
        matched.append(f"Đồ uống yêu thích của bạn là {facts['favorite_drink']}")
    if any(k in low for k in ("món ăn", "ăn")) and "favorite_food" in facts:
        matched.append(f"Món ăn yêu thích của bạn là {facts['favorite_food']}")
    if any(k in low for k in ("thú cưng", "nuôi")) and "pet" in facts:
        matched.append(f"Thú cưng của bạn là {facts['pet']}")
    if any(k in low for k in ("quan tâm", "sở thích", "thích")) and "interests" in facts:
        matched.append(f"Bạn quan tâm đến {facts['interests']}")
    if any(k in low for k in ("style", "phong cách", "trả lời")) and "response_style" in facts:
        matched.append(f"Style trả lời bạn muốn là {facts['response_style']}")

    if matched:
        return ". ".join(matched) + "."

    # Fallback: if the user asks a general question and some facts exist in this thread
    if facts and any(k in low for k in ("biết gì", "nhớ gì", "tóm tắt", "thông tin")):
        return "; ".join(f"{k}: {v}" for k, v in facts.items()) + "."

    return "Mình chưa có thông tin đó trong phiên trò chuyện hiện tại."


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Intentionally ignore user_id for cross-thread memory: Baseline only remembers within thread_id.
        _ = user_id
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        response_text = _answer_from_thread_messages(session.messages, message)
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        msgs = turn_messages(result.get("messages", []))
        response_text = message_text(msgs[-1]) if msgs else ""
        provider_tokens = input_tokens_from_usage(msgs)
        prompt_tokens = (
            provider_tokens
            if provider_tokens is not None
            else sum(estimate_tokens(m.get("content", "")) for m in session.messages)
        )

        session.prompt_tokens_processed += prompt_tokens
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Bonus B3: build a LangChain v1 agent with InMemorySaver for within-thread memory."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            system_prompt=(
                "Bạn là trợ lý AI hữu ích. Chỉ dựa vào lịch sử trong phiên hội thoại hiện tại, "
                "không bịa thông tin nếu chưa được cung cấp. Trả lời ngắn gọn bằng tiếng Việt."
            ),
            checkpointer=InMemorySaver(),
        )
