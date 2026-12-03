from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

_RECALL_FIELD_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", (r"\btên\b", r"là ai", r"biết .+ không", r"tóm tắt")),
    ("location", (r"ở đâu", r"nơi ở", r"đang sống", r"sống ở", r"còn ở")),
    ("profession", (r"nghề", r"công việc", r"làm gì")),
    ("response_style", (r"\bstyle\b", r"kiểu trả lời", r"cách trả lời", r"trả lời như thế nào", r"phong cách")),
    ("interests", (r"quan tâm", r"sở thích", r"kỹ thuật", r"tóm tắt")),
    ("favorite_drink", (r"đồ uống", r"thức uống", r"uống gì")),
    ("favorite_food", (r"món ăn", r"ăn gì")),
    ("pet", (r"nuôi con gì", r"nuôi gì", r"thú cưng", r"con gì", r"\bnuôi\b")),
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _requested_fields(message: str) -> list[str]:
    folded = _fold(message)
    is_query = (
        "?" in message
        or any(
            cue in folded
            for cue in (
                "nhắc lại",
                "tóm tắt",
                "là gì",
                "tên gì",
                "ở đâu",
                "nghề gì",
                "con gì",
                "đâu mới là",
                "như thế nào",
                "còn ở",
                "có sống ở",
                "có biết",
                "là ai",
            )
        )
    )
    if not is_query:
        return []

    fields: list[str] = []
    for field_name, patterns in _RECALL_FIELD_PATTERNS:
        if any(re.search(pat, folded) for pat in patterns):
            fields.append(field_name)
    return fields


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: combines short-term memory, persistent `User.md`, and compact memory."""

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
        self._thread_memory_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (live mode is an optional bonus)."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_memory_keys.get(thread_id)
        if not keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(key) for key in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        mem_key = self._memory_key(user_id, thread_id)
        self._thread_memory_keys.setdefault(thread_id, set()).add(mem_key)

        # 1. Extract stable profile facts respecting confidence_threshold (Bonus B1).
        updates = extract_profile_updates(message, confidence_threshold=self.config.confidence_threshold)

        # 2. Persist updates into per-user `User.md`.
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message into compact memory (may trigger compaction).
        self.compact_memory.append(mem_key, "user", message)

        # 4. Measure prompt context tokens ONCE (User.md + summary + recent kept messages).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response grounded in persisted profile + thread context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant message into compact memory and update counters.
        self.compact_memory.append(mem_key, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
        summary_text = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m["content"]) for m in recent_messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        requested = _requested_fields(message)

        if requested:
            # Fallback to current thread context only if a field is not yet in User.md.
            if any(field_name not in facts for field_name in requested):
                ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
                for msg in ctx["messages"]:  # type: ignore[index]
                    if msg["role"] == "user":
                        for k, v in extract_profile_updates(
                            msg["content"], confidence_threshold=self.config.confidence_threshold
                        ).items():
                            facts.setdefault(k, v)

            items = [
                f"{PROFILE_FIELDS.get(field_name, field_name)}: {facts[field_name]}"
                for field_name in requested
                if field_name in facts
            ]
            if not items:
                return "Mình chưa có thông tin đó trong hồ sơ của bạn."

            style_pref = _fold(facts.get("response_style", ""))
            if "bullet" in style_pref and len(items) > 1:
                return "\n".join(f"- {item}" for item in items)
            return "Theo hồ sơ hiện tại của bạn: " + "; ".join(items) + "."

        # Non-recall turn: concise acknowledgement without leaking stale/rejected values.
        if facts:
            return "Đã ghi nhận và cập nhật ngữ cảnh theo hồ sơ của bạn."
        return "Đã ghi nhận nội dung trong phiên hiện tại."

    def _maybe_build_langchain_agent(self):
        """Optional bonus live-mode hook (requires live dependencies and credentials)."""

        return build_chat_model(self.config.model)
