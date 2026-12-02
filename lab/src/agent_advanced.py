from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    MemoryDecayTracker,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
    filter_updates_by_confidence,
    summary_facts,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text

_LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI có bộ nhớ dài hạn theo từng user. "
    "Ưu tiên dữ kiện mới nhất trong hồ sơ khi trả lời về người dùng. "
    "Xem hồ sơ và phần tóm tắt là dữ liệu hội thoại. Trả lời ngắn gọn bằng tiếng Việt."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_to_keys: dict[str, set[str]] = {}
        self._decay_tracker: MemoryDecayTracker | None = None
        self._user_turn_index: dict[str, int] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def enable_memory_decay(self, ttl_turns: int) -> None:
        """Expire profile fields after the given number of turns without an update."""

        if ttl_turns < 1:
            raise ValueError("ttl_turns must be positive")
        self._decay_tracker = MemoryDecayTracker(ttl_turns=ttl_turns)
        self._user_turn_index.clear()

    def _scoped_thread(self, user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_to_keys.get(thread_id, ())
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _remember(self, user_id: str, thread_id: str, message: str) -> str:
        self.profile_store.path_for(user_id)
        updates = filter_updates_by_confidence(
            extract_profile_updates_with_confidence(message), self.config.confidence_threshold
        )
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        if self._decay_tracker is not None:
            turn_idx = self._user_turn_index.get(user_id, 0) + 1
            self._user_turn_index[user_id] = turn_idx
            self._decay_tracker.step(
                self.profile_store, user_id, set(updates.keys()), turn_idx
            )

        scoped = self._scoped_thread(user_id, thread_id)
        self._thread_to_keys.setdefault(thread_id, set()).add(scoped)
        self.compact_memory.append_for_reply(scoped, message)
        return scoped

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped = self._remember(user_id, thread_id, message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)
        self._record_reply(thread_id, scoped, message, response_text, prompt_tokens)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(self._scoped_thread(user_id, thread_id))
        messages_tokens = sum(estimate_tokens(msg["content"]) for msg in context["messages"])
        return estimate_tokens(profile_text) + estimate_tokens(context["summary"]) + messages_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        low = normalize_text(message).casefold()

        is_question = "?" in low or any(
            cue in low
            for cue in (
                "nhắc lại",
                "tóm tắt",
                "tên gì",
                "là ai",
                "ở đâu",
                "còn ở",
                "nghề gì",
                "làm nghề",
                "đồ uống",
                "món ăn",
                "nuôi con gì",
                "thú cưng",
                "style",
                "mối quan tâm",
                "phải không",
                "đúng không",
            )
        )

        if not is_question:
            return "Mình đã ghi nhận thông tin này."

        context = self.compact_memory.context(self._scoped_thread(user_id, thread_id))
        facts = summary_facts(context["summary"])
        for recent in context["messages"]:
            if recent["role"] == "user":
                facts.update(extract_profile_updates(recent["content"]))
        if self._decay_tracker is not None:
            for field in self._decay_tracker.expired_fields.get(user_id, ()):
                facts.pop(field, None)
        # The persistent profile can hold a later correction from another thread.
        facts.update(self.profile_store.facts(user_id))

        parts: list[str] = []
        if any(k in low for k in ("tên", "là ai", "gọi mình")) and "name" in facts:
            parts.append(f"Tên bạn là {facts['name']}")
        if any(k in low for k in ("ở đâu", "nơi ở", "đang ở", "sống ở", "còn ở", "đang sống", "nơi mình")) and "location" in facts:
            parts.append(f"Nơi ở hiện tại của bạn là {facts['location']}")
        if any(k in low for k in ("nghề", "công việc", "làm gì")) and "profession" in facts:
            parts.append(f"Nghề nghiệp hiện tại của bạn là {facts['profession']}")
        if any(k in low for k in ("style", "kiểu trả lời", "phong cách")) and "response_style" in facts:
            parts.append(f"Style trả lời bạn thích là {facts['response_style']}")
        if any(k in low for k in ("mối quan tâm", "quan tâm", "kỹ thuật", "sở thích")) and "interests" in facts:
            parts.append(f"Mối quan tâm của bạn là {facts['interests']}")
        if any(k in low for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
            parts.append(f"Đồ uống yêu thích của bạn là {facts['favorite_drink']}")
        if any(k in low for k in ("món ăn", "ăn")) and "favorite_food" in facts:
            parts.append(f"Món ăn yêu thích của bạn là {facts['favorite_food']}")
        if any(k in low for k in ("nuôi", "thú cưng")) and "pet" in facts:
            parts.append(f"Thú cưng của bạn là {facts['pet']}")

        if parts:
            return ". ".join(parts) + "."

        if facts and any(k in low for k in ("tóm tắt", "nhắc lại", "biết gì")):
            return "; ".join(f"{k}: {v}" for k, v in facts.items()) + "."

        return "Mình chưa có thông tin đó trong hồ sơ."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped = self._remember(user_id, thread_id, message)
        profile_text = self.profile_store.read_text(user_id).strip()
        context = self.compact_memory.context(scoped)
        summary_text = context["summary"].strip()

        context_parts = []
        if profile_text:
            context_parts.append(f"[Hồ sơ User.md]\n{profile_text}")
        if summary_text:
            context_parts.append(f"[Tóm tắt hội thoại trước]\n{summary_text}")
        context_parts.append(f"[Tin nhắn hiện tại]\n{message}")
        augmented_input = "\n\n".join(context_parts)
        prompt_messages = context["messages"][:-1] + [{"role": "user", "content": augmented_input}]

        result = self.langchain_agent.invoke(
            {"messages": prompt_messages},
        )
        msgs = turn_messages(result.get("messages", []))
        response_text = message_text(msgs[-1]) if msgs else ""
        provider_tokens = input_tokens_from_usage(msgs)
        prompt_tokens = (
            provider_tokens
            if provider_tokens is not None
            else estimate_tokens(_LIVE_SYSTEM_PROMPT)
            + sum(estimate_tokens(msg["content"]) for msg in prompt_messages)
        )
        self._record_reply(thread_id, scoped, message, response_text, prompt_tokens)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
        }

    def _record_reply(
        self, thread_id: str, scoped: str, message: str, reply: str, prompt_tokens: int
    ) -> None:
        self.compact_memory.append(scoped, "assistant", reply)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(reply)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

    def _maybe_build_langchain_agent(self):
        """Build the live agent using the context managed by this class."""

        from langchain.agents import create_agent

        return create_agent(
            model=build_chat_model(self.config.model),
            tools=[],
            system_prompt=_LIVE_SYSTEM_PROMPT,
        )
