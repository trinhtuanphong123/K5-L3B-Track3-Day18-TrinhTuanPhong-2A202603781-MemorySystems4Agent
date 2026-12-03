from __future__ import annotations

import dataclasses
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates_with_confidence


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    """Build an isolated offline LabConfig backed by `tmp_path`."""

    base = load_config(Path(__file__).resolve().parents[3])
    defaults = {
        "state_dir": tmp_path / "state",
        "compact_threshold_tokens": 90,
        "compact_keep_messages": 2,
        "live_mode": False,
    }
    defaults.update(overrides)
    cfg = dataclasses.replace(base, **defaults)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` CRUD, single-occurrence edit, isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    written_path = store.write_text("alice", "# Profile\n- location: Huế và Huế\n")
    assert written_path == store.path_for("alice")
    assert written_path.exists()
    assert store.read_text("alice") == "# Profile\n- location: Huế và Huế\n"

    # Edit replaces only the first occurrence and returns True.
    assert store.edit_text("alice", "Huế", "Đà Lạt") is True
    assert store.read_text("alice") == "# Profile\n- location: Đà Lạt và Huế\n"
    assert store.file_size("alice") == len("# Profile\n- location: Đà Lạt và Huế\n".encode("utf-8"))

    # Missing target returns False without corrupting content.
    assert store.edit_text("alice", "không tồn tại", "mới") is False
    assert store.read_text("alice") == "# Profile\n- location: Đà Lạt và Huế\n"

    # Separate users do not collide.
    store.write_text("bob", "# Profile\n- location: Cần Thơ\n")
    assert store.read_text("bob") == "# Profile\n- location: Cần Thơ\n"
    assert "Cần Thơ" not in store.read_text("alice")

    # Unsafe user IDs cannot escape root_dir.
    with pytest.raises(ValueError):
        store.path_for("../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep recent messages, and preserve older facts."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread-long", "user", "Mình tên là Minh Thư và đang sống ở Cần Thơ.")
    for idx in range(10):
        manager.append(
            "thread-long",
            "user",
            f"Đoạn bối cảnh phân tích kiến trúc agent và chi phí bộ nhớ dài số {idx}. " * 6,
        )
    manager.append("thread-long", "user", "Tin gần nhất thứ nhất.")
    manager.append("thread-long", "user", "Tin gần nhất thứ hai.")

    ctx = manager.context("thread-long")
    assert manager.compaction_count("thread-long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-long")
    assert len(ctx["messages"]) == 2
    assert [m["content"] for m in ctx["messages"]] == ["Tin gần nhất thứ nhất.", "Tin gần nhất thứ hai."]
    assert "minh thư" in _norm(str(ctx["summary"]))
    assert "cần thơ" in _norm(str(ctx["summary"]))

    # Another thread remains completely independent.
    manager.append("thread-short", "user", "Xin chào.")
    assert manager.compaction_count("thread-short") == 0
    assert manager.context("thread-short")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new threads & restarts while Baseline forgets across threads."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Minh Thư. Mình đang sống ở Cần Thơ và làm data engineer. Đồ uống yêu thích là trà đào."
    baseline.reply("minhthu", "session-1", intro)
    advanced.reply("minhthu", "session-1", intro)

    # Baseline remembers inside the same thread, but forgets in a fresh thread.
    same_thread = _norm(baseline.reply("minhthu", "session-1", "Mình tên gì?")["response"])
    assert "minh thư" in same_thread

    base_fresh = _norm(baseline.reply("minhthu", "session-2", "Mình tên gì và đang ở đâu?")["response"])
    assert "minh thư" not in base_fresh
    assert "cần thơ" not in base_fresh
    assert baseline.memory_file_size("minhthu") == 0

    # Advanced persists to disk and recalls after creating a brand-new instance and thread.
    assert advanced.memory_file_size("minhthu") > 0
    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_fresh = _norm(
        restarted.reply(
            "minhthu",
            "session-2",
            "Mình tên gì, đang ở đâu, làm nghề gì và đồ uống yêu thích là gì?",
        )["response"]
    )
    assert "minh thư" in adv_fresh
    assert "cần thơ" in adv_fresh
    assert "data engineer" in adv_fresh
    assert "trà đào" in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify compact memory cuts cumulative prompt tokens vs Baseline on a long thread."""

    cfg = make_config(tmp_path, compact_threshold_tokens=80, compact_keep_messages=2)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = (
            f"Lượt {idx}: Thảo luận chi tiết về hệ thống memory, latency, chi phí prompt và "
            f"đánh giá chất lượng hội thoại dài trong môi trường production. " * 6
        )
        baseline.reply("stress_user", "long-thread", turn)
        advanced.reply("stress_user", "long-thread", turn)

    assert baseline.compaction_count("long-thread") == 0
    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


def test_out_of_dataset_correction_noise_and_shared_thread_isolation(tmp_path: Path) -> None:
    """Verify unseen names/cities/jobs, correction overwrites, noise rejection, and user isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    # User A teaches initial facts, then corrects location & profession, plus noise/joke/question.
    agent.reply("user_alpha", "shared-thread", "Mình tên là Phạm Quốc Bảo. Mình đang sống ở Hải Phòng và làm data engineer.")
    agent.reply("user_alpha", "shared-thread", "Mình không còn ở Hải Phòng, giờ chuyển sang sống ở Đà Lạt.")
    agent.reply("user_alpha", "shared-thread", "Mình không còn làm data engineer nữa, giờ chuyển sang AI researcher.")
    agent.reply("user_alpha", "shared-thread", "Vinh chỉ là nơi đi họp hai ngày, mình không sống ở đó.")
    agent.reply("user_alpha", "shared-thread", "Có lúc mình đùa rằng chuyển sang làm ca sĩ, nhưng đó chỉ là câu đùa.")
    agent.reply("user_alpha", "shared-thread", "Mình có sống ở Hải Phòng không?")

    # User B uses the EXACT same thread_id string without leaking into User A.
    agent.reply("user_beta", "shared-thread", "Mình tên là Lê Thu Hà. Mình đang sống ở Quy Nhơn và làm giảng viên.")

    ans_a = _norm(agent.reply("user_alpha", "fresh-a", "Mình tên gì, hiện ở đâu và làm nghề gì?")["response"])
    assert "phạm quốc bảo" in ans_a
    assert "đà lạt" in ans_a
    assert "ai researcher" in ans_a
    assert "hải phòng" not in ans_a
    assert "vinh" not in ans_a
    assert "data engineer" not in ans_a
    assert "ca sĩ" not in ans_a
    assert "lê thu hà" not in ans_a

    ans_b = _norm(agent.reply("user_beta", "fresh-b", "Mình tên gì, hiện ở đâu và làm nghề gì?")["response"])
    assert "lê thu hà" in ans_b
    assert "quy nhơn" in ans_b
    assert "giảng viên" in ans_b
    assert "phạm quốc bảo" not in ans_b


def test_bonus_b1_confidence_threshold_filters_hedged_facts(tmp_path: Path) -> None:
    """Bonus B1: verify confidence_threshold blocks hedged/low-confidence facts at 0.7 but allows at 0.3."""

    hedged_msg = "Có lẽ mình sẽ chuyển sang sống ở Vũng Tàu."
    certain_msg = "Mình đang sống ở Quy Nhơn."

    scored_hedged = extract_profile_updates_with_confidence(hedged_msg)
    scored_certain = extract_profile_updates_with_confidence(certain_msg)
    assert "location" in scored_hedged and scored_hedged["location"][1] < 0.7
    assert "location" in scored_certain and scored_certain["location"][1] >= 0.7

    # High threshold (default 0.7): hedged fact must NOT overwrite certain fact.
    cfg_strict = make_config(tmp_path / "strict", confidence_threshold=0.7)
    strict_agent = AdvancedAgent(cfg_strict, force_offline=True)
    strict_agent.reply("u1", "t1", certain_msg)
    strict_agent.reply("u1", "t1", hedged_msg)
    strict_ans = _norm(strict_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "quy nhơn" in strict_ans
    assert "vũng tàu" not in strict_ans

    # Low threshold (0.3): hedged fact passes threshold and updates User.md.
    cfg_loose = make_config(tmp_path / "loose", confidence_threshold=0.3)
    loose_agent = AdvancedAgent(cfg_loose, force_offline=True)
    loose_agent.reply("u1", "t1", certain_msg)
    loose_agent.reply("u1", "t1", hedged_msg)
    loose_ans = _norm(loose_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "vũng tàu" in loose_ans


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    """Bonus B2: verify deterministic time + frequency decay keeps protected/reinforced facts and prunes stale ones."""

    store = UserProfileStore(tmp_path / "profiles")
    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    t_recent = t0 + timedelta(days=50)
    t_now = t0 + timedelta(days=55)

    # Initial facts recorded at t0 (hits=1 each).
    store.upsert_facts(
        "decay_user",
        {"name": "An Nhiên", "location": "Đà Lạt", "favorite_drink": "trà sen"},
        timestamp=t0,
        track_decay=True,
    )
    # Reinforce location a second time so hits=2.
    store.upsert_facts(
        "decay_user",
        {"location": "Đà Lạt"},
        timestamp=t0 + timedelta(days=5),
        track_decay=True,
    )
    # Add a fresh fact 5 days before `t_now`.
    store.upsert_facts(
        "decay_user",
        {"favorite_food": "bún bò"},
        timestamp=t_recent,
        track_decay=True,
    )

    size_before = store.file_size("decay_user")
    removed = store.apply_decay(
        "decay_user",
        now=t_now,
        max_age_days=30.0,
        min_hits_to_keep=2,
        protected_fields=("name",),
    )

    assert removed == ["favorite_drink"]
    remaining = store.facts("decay_user")
    assert remaining["name"] == "An Nhiên"          # protected field survives
    assert remaining["location"] == "Đà Lạt"        # reinforced (hits=2) survives
    assert remaining["favorite_food"] == "bún bò"   # recent (5 days old) survives
    assert "favorite_drink" not in remaining        # stale + low-frequency decayed
    assert store.file_size("decay_user") < size_before
