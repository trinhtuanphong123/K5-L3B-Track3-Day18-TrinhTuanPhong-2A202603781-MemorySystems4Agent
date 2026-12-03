from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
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
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session (per-thread) memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return agent response dict with deterministic offline accounting."""

        _ = user_id  # Baseline isolates strictly by thread_id and keeps no user profile.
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

    def _session_facts(self, session: SessionState) -> dict[str, str]:
        """Extract facts strictly from prior user turns inside this single thread."""

        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] != "user":
                continue
            updates = extract_profile_updates(msg["content"], confidence_threshold=self.config.confidence_threshold)
            facts.update(updates)
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline replays the entire uncompacted thread history on every turn.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        requested = _requested_fields(message)
        if requested:
            facts = self._session_facts(session)
            found = [
                f"{PROFILE_FIELDS.get(field_name, field_name)}: {facts[field_name]}"
                for field_name in requested
                if field_name in facts
            ]
            if found:
                response_text = "Theo nội dung trong phiên này: " + "; ".join(found) + "."
            else:
                response_text = "Mình chưa có thông tin đó trong phiên hiện tại."
        else:
            response_text = "Đã ghi nhận thông tin trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional bonus live-mode hook (requires live dependencies and credentials)."""

        return build_chat_model(self.config.model)
