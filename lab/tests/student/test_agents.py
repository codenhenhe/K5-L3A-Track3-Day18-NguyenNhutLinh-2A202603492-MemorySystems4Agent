from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config in tmp_path with a low compact threshold for tests."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# User\n- location: Huế\n- note: Huế\n")
    store.write_text("bob", "# User\n- location: Hà Nội\n")

    assert path == store.path_for("alice")
    assert store.edit_text("alice", "Huế", "Đà Nẵng") is True
    assert store.read_text("alice") == "# User\n- location: Đà Nẵng\n- note: Huế\n"
    assert store.edit_text("alice", "không tồn tại", "Sài Gòn") is False
    assert "Hà Nội" in store.read_text("bob")
    assert store.file_size("alice") == len(store.read_text("alice").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and earlier facts."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=90, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Minh Tâm.")
    for idx in range(12):
        manager.append(
            "t1",
            "user",
            f"Ngữ cảnh dài thứ {idx}: kiểm tra nén lịch sử hội thoại nhiều lượt. " * 4,
        )

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert len(ctx["messages"]) == 2
    assert "minh tâm" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("other") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced remembers across threads & restarts while Baseline forgets in a fresh thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    baseline.reply("u1", "old", "Mình tên là Bảo Ngọc và mình đang sống ở Cần Thơ.")
    advanced.reply("u1", "old", "Mình tên là Bảo Ngọc và mình đang sống ở Cần Thơ.")

    base_same = _norm(baseline.reply("u1", "old", "Mình tên gì?")["response"])
    base_new = _norm(baseline.reply("u1", "new", "Mình tên gì và đang ở đâu?")["response"])
    assert "bảo ngọc" in base_same
    assert "bảo ngọc" not in base_new and "cần thơ" not in base_new
    assert baseline.memory_file_size("u1") == 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = _norm(restarted.reply("u1", "new", "Mình tên gì và đang ở đâu?")["response"])
    assert "bảo ngọc" in adv_new and "cần thơ" in adv_new
    assert restarted.memory_file_size("u1") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt token load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        msg = f"Lượt {idx}: " + ("Nội dung dài về kiến trúc agent và tối ưu ngữ cảnh. " * 6)
        baseline.reply("reader", "long_thread", msg)
        advanced.reply("reader", "long_thread", msg)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_correction_and_noise_isolation_outside_dataset(tmp_path: Path) -> None:
    """Extra case outside dataset: verify relocation correction, noise filtering, and user isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_x", "t1", "Mình tên là Hải Đăng, đang sống ở Hải Phòng và làm data engineer.")
    agent.reply("user_x", "t1", "Mình không còn ở Hải Phòng nữa, giờ chuyển sang sống ở Quy Nhơn.")
    agent.reply("user_x", "t1", "Bangkok chỉ là nơi đi họp tuần trước, mình không sống ở đó.")
    agent.reply("user_y", "t1", "Mình tên là Thảo Vy, đang sống ở Đà Lạt.")

    ans_x = _norm(agent.reply("user_x", "fresh", "Mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "hải đăng" in ans_x and "quy nhơn" in ans_x and "data engineer" in ans_x
    assert "hải phòng" not in ans_x and "bangkok" not in ans_x and "thảo vy" not in ans_x
    agent.reply("user_x", "correction", "Giờ mình đang sống ở Hội An.")
    ans_old = _norm(agent.reply("user_x", "t1", "Mình đang ở đâu?")["response"])
    assert "hội an" in ans_old and "quy nhơn" not in ans_old


def test_profile_ids_are_distinct_and_legacy_owner_is_checked(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    legacy = store.root_dir / "linh" / "User.md"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("# User Profile:  linh \n\n- **name**: Người cũ\n", encoding="utf-8")

    legacy_slug = "L_nh_" + hashlib.sha256("Lình".encode("utf-8")).hexdigest()[:8]
    legacy_unicode = store.root_dir / legacy_slug / "User.md"
    legacy_unicode.parent.mkdir(parents=True)
    legacy_unicode.write_text("# User Profile: Lình\n\n- **name**: Tên cũ\n", encoding="utf-8")

    assert store.facts(" linh ") == {"name": "Người cũ"}
    assert store.read_text("linh") == ""
    assert store.facts("Lình") == {"name": "Tên cũ"}
    assert store.read_text(legacy_slug) == ""
    store.upsert_facts(" linh ", {"location": "Huế"})
    store.write_text("linh", "Hồ sơ riêng")
    store.write_text("Linh", "Hồ sơ khác")
    store.write_text("Lình", "Hồ sơ Unicode")
    store.write_text(legacy_slug, "ID dạng slug")

    assert store.facts(" linh ") == {"name": "Người cũ", "location": "Huế"}
    assert store.read_text("linh") == "Hồ sơ riêng"
    assert store.read_text("Linh") == "Hồ sơ khác"
    assert store.read_text("Lình") == "Hồ sơ Unicode"
    assert store.read_text(legacy_slug) == "ID dạng slug"
    assert "- **location**" not in legacy.read_text(encoding="utf-8")


def test_transient_food_and_jokes_do_not_replace_profile_facts(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u1", "first", "Món ăn yêu thích của mình là cơm tấm. Mình làm backend engineer.")
    agent.reply("u1", "first", "Trưa mình ăn bún bò. Mình chuyển sang làm phi công, đó chỉ là câu đùa.")

    answer = _norm(agent.reply("u1", "fresh", "Món ăn mình thích và nghề nghiệp hiện tại là gì?")["response"])
    assert "cơm tấm" in answer and "backend engineer" in answer
    assert "bún bò" not in answer and "phi công" not in answer

    agent.reply("u1", "first", "Mình ăn bánh xèo và thấy đúng là món ruột. Hãy trả lời gọn.")
    answer = _norm(agent.reply("u1", "fresh-2", "Món ăn và phong cách trả lời mình thích là gì?")["response"])
    assert "bánh xèo" in answer and "ngắn gọn" in answer


def test_advanced_recalls_from_recent_and_summary_without_leaking(tmp_path: Path) -> None:
    config = replace(make_config(tmp_path), confidence_threshold=1.0)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("user_a", "shared", "Mình tên là Thanh Trúc.")
    assert agent.memory_file_size("user_a") == 0
    assert "thanh trúc" in _norm(agent.reply("user_a", "shared", "Mình tên gì?")["response"])

    for index in range(6):
        agent.reply("user_a", "shared", f"Ghi chú thuần kỹ thuật {index}. " * 20)
    context = agent.compact_memory.context(agent._scoped_thread("user_a", "shared"))
    assert "thanh trúc" in _norm(context["summary"])
    assert all("thanh trúc" not in _norm(msg["content"]) for msg in context["messages"])
    assert "thanh trúc" in _norm(agent.reply("user_a", "shared", "Mình tên gì?")["response"])
    assert "thanh trúc" not in _norm(agent.reply("user_b", "shared", "Mình tên gì?")["response"])
    assert "thanh trúc" not in _norm(agent.reply("user_a", "fresh", "Mình tên gì?")["response"])


def test_advanced_counts_current_message_once_with_zero_recent_limit(tmp_path: Path) -> None:
    config = replace(make_config(tmp_path), compact_keep_messages=0)
    agent = AdvancedAgent(config, force_offline=True)
    message = "Đây là ghi chú kỹ thuật dài. " * 40

    reply = agent.reply("u1", "thread", message)

    assert reply["prompt_tokens"] == estimate_tokens(message)
    assert agent.compaction_count("thread") > 0
    assert agent.compact_memory.context(agent._scoped_thread("u1", "thread"))["messages"] == []
