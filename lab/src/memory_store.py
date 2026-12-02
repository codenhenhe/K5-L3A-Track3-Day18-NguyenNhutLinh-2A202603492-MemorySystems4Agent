from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_UNSAFE_ID_CHARS = re.compile(r"[\\/:]|\.\.")
_LEGACY_PLAIN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")

_QUESTION_OR_META_RE = re.compile(
    r"(?:\?|\b(?:phải không|đúng không|có phải|là gì|ở đâu|khi nào|bao nhiêu|như thế nào|vì sao|tại sao)\s*$|"
    r"\b(?:thử nhớ|hỏi lại|hỏi tiếp|nhắc lại|đừng lấy|ví dụ cũ)\b)",
    re.IGNORECASE,
)
_NOISE_PHRASES = (
    "chỉ là câu đùa",
    "nói đùa",
    "đùa thôi",
    "chỉ là nơi đi họp",
    "đi họp",
    "công tác",
    "du lịch",
    "ghé thăm",
    "ghé qua",
    "tạm thời",
    "ví dụ cũ",
    "đừng lấy",
)
_NEGATION_RE = re.compile(
    r"\b(?:không còn|không sống|không ở|không làm|không phải|không thích|chưa từng|chẳng phải|đừng)\b",
    re.IGNORECASE,
)
_GENERIC_STOP_VALUES = {"gì", "nào", "đâu", "mình thích", "việc", "đúng việc của nó", "nơi ở hiện tại"}


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized text length."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if (
            not isinstance(user_id, str)
            or not user_id.strip()
            or not user_id.isprintable()
            or _UNSAFE_ID_CHARS.search(user_id)
            or user_id.strip() == "."
        ):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        # The legacy folder names never start with "~".
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        return self._profile_path(f"~{digest}")

    def _profile_path(self, folder: str) -> Path:
        relative_path = Path(folder) / "User.md"
        path = self.root_dir / relative_path
        if path.resolve() != self.root_dir.resolve() / relative_path:
            raise ValueError("Profile path must stay under its own directory")
        return path

    def _readable_path(self, user_id: str) -> Path:
        path = self.path_for(user_id)
        if path.exists():
            return path

        # The old path could alias a different ID. Read it only when its header
        # identifies the original user exactly. Updates go to the new path.
        cleaned = user_id.strip()
        if _LEGACY_PLAIN_ID_RE.fullmatch(cleaned):
            legacy_folder = cleaned
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned).strip("._") or "user"
            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:8]
            legacy_folder = f"{slug}_{digest}"
        if len(legacy_folder.encode("utf-8")) > 255:
            return path
        legacy_path = self._profile_path(legacy_folder)
        if legacy_path.is_file():
            with legacy_path.open(encoding="utf-8") as file:
                if file.readline().rstrip("\r\n") == f"# User Profile: {user_id}":
                    return legacy_path
        return path

    def read_text(self, user_id: str) -> str:
        path = self._readable_path(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            try:
                file.write(content)
                file.close()
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self._readable_path(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse key-value facts from `User.md`."""

        content = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in content.splitlines():
            match = re.match(r"^-\s*\*\*([^*:]+)\*\*:\s*(.+?)\s*$", line.strip())
            if match:
                parsed[match.group(1).strip()] = match.group(2).strip()
        return parsed

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge extracted updates into `User.md` and persist."""

        merged = self.facts(user_id)
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if clean_val:
                merged[key] = clean_val
        lines = [f"# User Profile: {user_id}", ""]
        for key, value in merged.items():
            lines.append(f"- **{key}**: {value}")
        content = "\n".join(lines).rstrip() + "\n"
        return self.write_text(user_id, content)

    def remove_facts(self, user_id: str, keys: list[str] | set[str]) -> list[str]:
        """Remove specified fact keys from `User.md` (used by controlled memory decay)."""

        current = self.facts(user_id)
        removed = [k for k in keys if k in current]
        if not removed:
            return []
        for k in removed:
            current.pop(k, None)
        lines = [f"# User Profile: {user_id}", ""]
        for key, value in current.items():
            lines.append(f"- **{key}**: {value}")
        content = "\n".join(lines).rstrip() + "\n"
        self.write_text(user_id, content)
        return removed


def _is_question_or_meta(sentence: str) -> bool:
    norm = normalize_text(sentence)
    if norm.casefold().startswith("nếu "):
        return True
    return bool(_QUESTION_OR_META_RE.search(norm))


def _is_noise_or_negated(clause: str) -> bool:
    low = normalize_text(clause).casefold()
    if any(phrase in low for phrase in _NOISE_PHRASES):
        return True
    if _NEGATION_RE.search(low):
        return True
    return False


def _clean_value(raw: str) -> str:
    val = normalize_text(raw).strip(" .,;:!?\"'")
    if val.casefold() in _GENERIC_STOP_VALUES:
        return ""
    return val


def _extract_from_clause(clause: str, updates: dict[str, str]) -> None:
    if not clause or _is_noise_or_negated(clause):
        return

    # Name
    name_match = re.search(
        r"(?:tên mình là|mình tên là|tên là|gọi mình là|my name is)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if name_match:
        name = _clean_value(name_match.group(1))
        if name:
            updates["name"] = name

    # Location (prefer explicit living/relocation cues, fallback to known locations)
    loc_match = re.search(
        r"(?:chuyển sang sống ở|chuyển sang ở|chuyển về sống ở|chuyển về|chuyển đến|chuyển tới|đang sống ở|sống ở|đang ở|hiện ở|giờ ở|mình ở)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if loc_match:
        segment = loc_match.group(1)
        known = find_known_locations(segment)
        if known:
            updates["location"] = known[0][0]
        else:
            loc_clean = re.split(r"\b(?:và|nhưng|để|làm|cho)\b", segment, maxsplit=1, flags=re.IGNORECASE)[0]
            loc_clean = _clean_value(loc_clean)
            if loc_clean:
                updates["location"] = loc_clean
    else:
        known = find_known_locations(clause)
        if known and re.search(r"\b(?:ở|tại|sống|định cư)\b", clause, re.IGNORECASE):
            updates["location"] = known[0][0]

    # Profession
    prof_match = re.search(
        r"(?:nghề của mình(?: vẫn)? là|nghề nghiệp(?: hiện tại)?(?: thì)?(?: vẫn)? là|làm nghề|đang làm|mình làm|và làm|công việc(?: hiện tại)?(?: vẫn)? là|chuyển sang)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if prof_match:
        prof = re.split(r"\b(?:cho|tại|ở)\b", prof_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        prof = _clean_value(prof)
        if (
            prof
            and not find_known_locations(prof)
            and not _is_noise_or_negated(prof)
            and not re.match(r"^(?:việc|sạch|thử|gì|sao|đúng việc|sống)\b", prof, re.IGNORECASE)
        ):
            updates["profession"] = prof

    # Response style
    style_match = re.search(
        r"(?:style trả lời(?: mong muốn)?(?: là|:)?|hãy trả lời|trả lời theo kiểu|trả lời)\s+([^.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if style_match:
        style = _clean_value(style_match.group(1))
        if style.casefold() == "gọn":
            style = "ngắn gọn"
        if style and any(
            cue in style.casefold()
            for cue in ("ngắn", "gọn", "bullet", "ví dụ", "chi tiết", "thực tế", "thực chiến", "súc tích")
        ):
            updates["response_style"] = style

    # Favorite drink
    drink_match = re.search(
        r"(?:đồ uống yêu thích(?: của mình)?(?: là)?|thích uống|vẫn uống)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if drink_match:
        drink = re.split(r"\b(?:như cũ|nhưng)\b", drink_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        drink = _clean_value(drink)
        if drink and not drink.casefold().startswith("và "):
            updates["favorite_drink"] = drink

    # Favorite food
    food_match = re.search(
        r"(?:món (?:ăn yêu thích|ruột)(?: của mình)?(?: là)?|thích ăn)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if not food_match:
        food_match = re.search(
            r"\bmình ăn\s+(.*?)\s+và (?:thấy|nghĩ)\s+(?:đúng là\s+)?món (?:ruột|yêu thích)\b",
            clause,
            re.IGNORECASE,
        )
    if food_match:
        food = _clean_value(food_match.group(1))
        if food:
            updates["favorite_food"] = food

    # Pet
    pet_match = re.search(
        r"(?:thú cưng(?: của mình)?(?: là)?|mình nuôi|đang nuôi)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if pet_match:
        pet = _clean_value(pet_match.group(1))
        if pet:
            updates["pet"] = pet


_HEDGE_RE = re.compile(
    r"\b(?:có lẽ|hình như|chắc là|chắc hẳn|không chắc|tạm thời|có thể sẽ)\b",
    re.IGNORECASE,
)
_RETROSPECTIVE_JOKE_RE = re.compile(
    r"^(?:(?:đó|đấy)\s+)?(?:chỉ là (?:một )?câu đùa|đùa thôi)\b",
    re.IGNORECASE,
)


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Bonus B1: extract profile facts along with a deterministic confidence score in [0, 1]."""

    scored: dict[str, tuple[str, float]] = {}

    for sentence in split_sentences(message):
        if _is_question_or_meta(sentence):
            continue

        sentence_updates: dict[str, str] = {}
        if not _is_noise_or_negated(sentence):
            int_match = re.search(
                r"(?:mối quan tâm(?: kỹ thuật)?(?: là)?|quan tâm đến|đam mê|mình thích)\s+([^.;!?]+)",
                sentence,
                re.IGNORECASE,
            )
            if int_match and not re.search(
                r"\b(?:thích uống|thích ăn|thích trả lời|style trả lời|kiểu trả lời)\b",
                sentence,
                re.IGNORECASE,
            ):
                interest = _clean_value(int_match.group(1))
                if interest and any(
                    cue in interest.casefold()
                    for cue in ("python", "ai", "ml", "agent", "memory", "backend", "llm", "data")
                ):
                    sentence_updates["interests"] = interest

        clauses = [
            clause.strip() for clause in re.split(
                r"[,;]+|\b(?:nhưng|chứ)\b", sentence, flags=re.IGNORECASE
            )
            if clause.strip()
        ]
        for index, clause in enumerate(clauses):
            if index + 1 < len(clauses) and _RETROSPECTIVE_JOKE_RE.match(clauses[index + 1]):
                continue
            _extract_from_clause(clause, sentence_updates)

        is_hedged = bool(_HEDGE_RE.search(normalize_text(sentence)))
        for key, value in sentence_updates.items():
            conf = 0.45 if is_hedged else (0.95 if key in {"name", "location", "profession"} else 0.85)
            scored[key] = (value, conf)

    return scored


def filter_updates_by_confidence(
    scored: dict[str, tuple[str, float]],
    threshold: float,
) -> dict[str, str]:
    """Keep only facts whose confidence meets or exceeds `threshold`."""

    return {key: val for key, (val, conf) in scored.items() if conf >= threshold}


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    return filter_updates_by_confidence(extract_profile_updates_with_confidence(message), 0.0)


@dataclass
class MemoryDecayTracker:
    """Bonus B2: deterministic turn-based memory decay for volatile profile keys."""

    ttl_turns: int
    protected_keys: tuple[str, ...] = ("name",)
    last_seen_turn: dict[str, dict[str, int]] = field(default_factory=dict)
    expired_fields: dict[str, set[str]] = field(default_factory=dict)

    def step(
        self,
        store: UserProfileStore,
        user_id: str,
        touched_keys: set[str] | list[str],
        turn_index: int,
    ) -> list[str]:
        """Update last-seen turn for active keys and expire stale non-protected keys."""

        user_turns = self.last_seen_turn.setdefault(user_id, {})
        existing = store.facts(user_id)
        for key in existing:
            user_turns.setdefault(key, turn_index)
        for key in touched_keys:
            user_turns[key] = turn_index

        expired = [
            key
            for key, seen_turn in list(user_turns.items())
            if key not in self.protected_keys and (turn_index - seen_turn) >= self.ttl_turns
        ]
        if expired:
            store.remove_facts(user_id, expired)
            for key in expired:
                user_turns.pop(key, None)
        expired_fields = self.expired_fields.setdefault(user_id, set())
        expired_fields.difference_update(touched_keys)
        expired_fields.update(expired)
        return expired


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            facts.update(extract_profile_updates(content))
        short = content[:90] + ("..." if len(content) > 90 else "")
        key = short.casefold()
        if key not in seen_snippets:
            seen_snippets.add(key)
            snippets.append(f"{role}: {short}")

    parts: list[str] = []
    if facts:
        fact_str = "; ".join(f"{k}={v}" for k, v in facts.items())
        parts.append(f"Facts: {fact_str}")
    if snippets and max_items > 0:
        parts.append(" | ".join(snippets[:max_items]))
    return "\n".join(parts)


def summary_facts(summary: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in summary.splitlines():
        if line.startswith("Facts: "):
            for item in line.removeprefix("Facts: ").split(";"):
                key, separator, value = item.partition("=")
                if separator and key.strip() in PROFILE_FIELDS:
                    facts[key.strip()] = value.strip()
    return facts


def _merge_summaries(existing_summary: str, new_summary: str, max_lines: int = 8) -> str:
    """Merge existing summary with newly compacted summary, keeping Facts intact."""

    if not existing_summary:
        return new_summary
    if not new_summary:
        return existing_summary

    facts_map = summary_facts(existing_summary)
    facts_map.update(summary_facts(new_summary))
    other_lines: list[str] = []
    seen_lines: set[str] = set()

    for block in (existing_summary, new_summary):
        for line in block.splitlines():
            line = line.strip()
            if line and not line.startswith("Facts: "):
                low = line.casefold()
                if low not in seen_lines:
                    seen_lines.add(low)
                    other_lines.append(line)

    merged: list[str] = []
    if facts_map:
        merged.append("Facts: " + "; ".join(f"{k}={v}" for k, v in facts_map.items()))
    if other_lines:
        merged.extend(other_lines[-max_lines:])
    return "\n".join(merged)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        self._append(thread_id, role, content, max(0, self.keep_messages))

    def append_for_reply(self, thread_id: str, content: str) -> None:
        """Keep the active user message verbatim until its reply is generated."""

        self._append(thread_id, "user", content, max(1, self.keep_messages))

    def _append(self, thread_id: str, role: str, content: str, keep_messages: int) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread["summary"])
        total_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(m.get("content", "")) for m in messages
        )
        if total_tokens > self.threshold_tokens and len(messages) > keep_messages:
            split_at = len(messages) - keep_messages
            new_summary = summarize_messages(messages[:split_at])
            thread["summary"] = _merge_summaries(summary, new_summary)
            thread["messages"] = messages[split_at:]
            thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[index]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if thread is None:
            return 0
        return int(thread["compactions"])
