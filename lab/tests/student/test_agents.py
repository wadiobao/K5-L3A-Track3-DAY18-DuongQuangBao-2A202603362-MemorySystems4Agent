from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline LabConfig rooted in `tmp_path` with fast compaction thresholds."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
        confidence_threshold=0.7,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` creation, single-occurrence editing, byte accounting, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("duong_bao") == ""
    assert store.file_size("duong_bao") == 0

    written_path = store.write_text("duong_bao", "Nơi ở: Cần Thơ và Cần Thơ")
    assert written_path == store.path_for("duong_bao")
    assert store.read_text("duong_bao") == "Nơi ở: Cần Thơ và Cần Thơ"

    # Isolate second user
    store.write_text("minh_anh", "Nơi ở: Hải Phòng")

    # Replace only first occurrence
    assert store.edit_text("duong_bao", "Cần Thơ", "Quy Nhơn") is True
    updated = store.read_text("duong_bao")
    assert updated == "Nơi ở: Quy Nhơn và Cần Thơ"
    assert store.edit_text("duong_bao", "chuỗi không có thật", "X") is False
    assert store.file_size("duong_bao") == len(updated.encode("utf-8"))
    assert store.read_text("minh_anh") == "Nơi ở: Hải Phòng"

    # Reject unsafe directory traversal IDs
    with pytest.raises(ValueError):
        store.path_for("../../outside")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while keeping recent messages and early stable facts."""

    del tmp_path
    manager = CompactMemoryManager(threshold_tokens=75, keep_messages=2)
    manager.append("thread_main", "user", "Mình tên là Dương Quang Bảo. Mình đang sống ở Quy Nhơn.")

    for step in range(12):
        filler = ("Ghi chú kiến trúc hệ thống phân tán và tối ưu độ trễ truy vấn. " * 6) + f"#{step}"
        manager.append("thread_main", "user", filler)

    last_two = ["Tin nhắn gần nhất số 1", "Tin nhắn gần nhất số 2"]
    for msg in last_two:
        manager.append("thread_main", "user", msg)

    ctx = manager.context("thread_main")
    assert manager.compaction_count("thread_main") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_main")
    assert ctx["messages"] == [{"role": "user", "content": m} for m in last_two]
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "dương quang bảo" in _norm(str(ctx["summary"]))
    assert "quy nhơn" in _norm(str(ctx["summary"]))

    # Separate thread remains untouched
    assert manager.compaction_count("thread_other") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls persisted facts across restarts/threads while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    teach_msg = "Mình tên là Dương Quang Bảo. Mình đang sống ở Cần Thơ và làm AI engineer."
    baseline.reply("bao_2a202603362", "session_1", teach_msg)
    advanced.reply("bao_2a202603362", "session_1", teach_msg)

    # Baseline remembers inside same thread, forgets in fresh thread, creates no User.md
    same_thread_ans = _norm(baseline.reply("bao_2a202603362", "session_1", "Mình tên gì?")["response"])
    fresh_base_ans = _norm(baseline.reply("bao_2a202603362", "session_2", "Mình tên gì?")["response"])
    assert "dương quang bảo" in same_thread_ans
    assert "dương quang bảo" not in fresh_base_ans
    assert baseline.memory_file_size("bao_2a202603362") == 0

    # Apply correction + noise + question on AdvancedAgent, then restart instance from disk
    advanced.reply(
        "bao_2a202603362",
        "session_1",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển ra sống ở Hải Phòng.",
    )
    advanced.reply(
        "bao_2a202603362",
        "session_1",
        "Đà Lạt chỉ là nơi đi công tác, mình không sống ở đó. Product manager chỉ là câu đùa, nghề của mình vẫn là AI engineer.",
    )
    advanced.reply("bao_2a202603362", "session_q", "Mình có còn sống ở Cần Thơ không?")

    restarted_advanced = AdvancedAgent(cfg, force_offline=True)
    recall_ans = _norm(
        restarted_advanced.reply(
            "bao_2a202603362",
            "session_fresh_after_restart",
            "Hiện tại mình tên gì, đang sống ở đâu và làm nghề gì?",
        )["response"]
    )
    assert "dương quang bảo" in recall_ans
    assert "hải phòng" in recall_ans
    assert "ai engineer" in recall_ans
    assert "cần thơ" not in recall_ans
    assert "đà lạt" not in recall_ans
    assert "product manager" not in recall_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on an identical 30-turn long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for turn in range(30):
        payload = (
            "Phân tích kiến trúc bộ nhớ cho tác tử thông minh với dữ liệu hội thoại dài hạn. " * 8
        ) + f"Lượt {turn}"
        baseline.reply("stress_user", "long_thread", payload)
        advanced.reply("stress_user", "long_thread", payload)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_out_of_dataset_nfd_unicode_and_user_isolation(tmp_path: Path) -> None:
    """Verify NFD decomposed Vietnamese input and strict multi-user profile isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    nfd_statement = unicodedata.normalize(
        "NFD", "Mình tên là Nguyễn Thảo Vy. Món ăn yêu thích là bún bò Huế."
    )
    agent.reply("user_vy", "t1", nfd_statement)
    agent.reply("user_khanh", "t1", "Mình tên là Trần Quốc Khánh. Món ăn yêu thích là phở tái.")

    vy_ans = _norm(agent.reply("user_vy", "fresh_vy", "Mình tên gì và món ăn yêu thích là gì?")["response"])
    assert "nguyễn thảo vy" in vy_ans and "bún bò huế" in vy_ans
    assert "trần quốc khánh" not in vy_ans and "phở tái" not in vy_ans


def test_bonus_b1_confidence_threshold_filtering(tmp_path: Path) -> None:
    """Bonus B1: prove `confidence_threshold` filters low-confidence hedged statements vs high-confidence facts."""

    hedged_msg = "Có lẽ năm sau mình đang cân nhắc chuyển tới Vũng Tàu. Hiện tại mình đang sống ở Quy Nhơn."
    candidates = extract_profile_candidates(hedged_msg)
    # High-confidence fact wins on `location`; pure hedged sentence yields low confidence (< 0.7)
    pure_hedged = "Có lẽ mình dự định chuyển sang sống ở Vũng Tàu."
    low_candidates = extract_profile_candidates(pure_hedged)
    assert "location" in low_candidates
    assert low_candidates["location"][1] < 0.7

    # High threshold (0.7) rejects tentative statement
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u1", "t1", pure_hedged)
    assert strict_agent.memory_file_size("u1") == 0

    # Relaxed threshold (0.3) accepts tentative statement
    relaxed_cfg = replace(make_config(tmp_path / "relaxed"), confidence_threshold=0.3)
    relaxed_agent = AdvancedAgent(relaxed_cfg, force_offline=True)
    relaxed_agent.reply("u1", "t1", pure_hedged)
    assert relaxed_agent.memory_file_size("u1") > 0
    ans = _norm(relaxed_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "vũng tàu" in ans


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    """Bonus B2: demonstrate deterministic turn/frequency decay and the risk of evicting valid unreinforced facts."""

    cfg = make_config(tmp_path)
    # Aggressive decay without core protection exposes forgetting risk on unreinforced facts
    decay_agent = AdvancedAgent(
        cfg,
        force_offline=True,
        decay_max_idle_turns=3,
        decay_protect_core=False,
    )

    # Turn 1: teach both name and favorite_food once
    decay_agent.reply("u_decay", "t1", "Mình tên là Bảo. Món ăn yêu thích là cao lầu.")
    # Turn 2: reinforce ONLY name (hits becomes 2 >= min_hits_to_keep)
    decay_agent.reply("u_decay", "t1", "Mình tên là Bảo.")

    # Turns 3..6: 4 unrelated turns -> favorite_food age exceeds max_idle_turns=3 with hits=1
    for idx in range(4):
        decay_agent.reply("u_decay", "t1", f"Hôm nay mình đọc tài liệu kỹ thuật phần {idx}.")

    facts, _, _ = decay_agent.profile_store.read_structured("u_decay")
    assert facts.get("name") == "Bảo"  # Survived due to reinforcement (hits >= 2)
    assert "favorite_food" not in facts  # Evicted due to idle age > 3 and hits == 1

    # Contrast: default core protection preserves unreinforced core facts
    safe_cfg = make_config(tmp_path / "safe")
    safe_agent = AdvancedAgent(
        safe_cfg,
        force_offline=True,
        decay_max_idle_turns=3,
        decay_protect_core=True,
    )
    safe_agent.reply("u_safe", "t1", "Mình tên là Bảo. Món ăn yêu thích là cao lầu.")
    for idx in range(5):
        safe_agent.reply("u_safe", "t1", f"Trao đổi chung lượt {idx}.")
    safe_facts, _, _ = safe_agent.profile_store.read_structured("u_safe")
    assert safe_facts.get("favorite_food") == "cao lầu"


def test_bonus_b3_live_routing_with_stub_provider(tmp_path: Path) -> None:
    """Bonus B3: verify live-mode prompt injection and provider usage_metadata accounting offline."""

    cfg = replace(make_config(tmp_path), live_mode=True)
    agent = AdvancedAgent(cfg, force_offline=True)

    captured_messages: list[list[object]] = []

    class StubChatModel:
        def invoke(self, messages: list[object]) -> object:
            captured_messages.append(messages)
            return SimpleNamespace(
                content="Chào Dương Quang Bảo tại Huế.",
                usage_metadata={"input_tokens": 42},
            )

    agent.langchain_agent = {"model": StubChatModel(), "tools": []}
    agent.force_offline = False

    out = agent.reply("u_live", "live_t1", "Mình tên là Dương Quang Bảo. Mình đang sống ở Huế.")
    assert out["mode"] == "live"
    assert out["provider_input_tokens"] == 42
    assert agent.provider_prompt_token_usage("live_t1") == 42
    assert len(captured_messages) == 1
    system_prompt_sent = getattr(captured_messages[0][0], "content", "")
    assert "<user_profile>" in system_prompt_sent
    assert "Dương Quang Bảo" in system_prompt_sent
    assert estimate_tokens(out["response"]) > 0
