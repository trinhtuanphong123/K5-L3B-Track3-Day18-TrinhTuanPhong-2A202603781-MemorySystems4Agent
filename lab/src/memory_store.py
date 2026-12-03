from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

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

DEFAULT_CONFIDENCE_THRESHOLD = 0.7

_SAFE_SIMPLE_USER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_PROFILE_LINE_RE = re.compile(r"^- (?:\*\*[^*]+\*\*\s*\(([a-z_]+)\)|([a-z_]+)):\s*(.+?)\s*$")
_DECAY_META_RE = re.compile(r"<!--\s*meta:([a-z_]+)\|updated=([^|]+)\|hits=(\d+)\s*-->")

_QUESTION_CUES = (
    "phải không",
    "đúng không",
    "không nhỉ",
    "là gì",
    "tên gì",
    "ở đâu",
    "làm nghề gì",
    "nghề gì",
    "nuôi con gì",
    "con gì",
    "đâu mới là",
    "nhắc lại giúp",
    "bạn có thể nhắc lại",
    "thử nhớ lại xem",
    "có sống ở",
    "có còn ở",
    "còn ở",
    "có biết",
    "mình là ai",
)

_JOKE_OR_NOISE_CUES = (
    "câu đùa",
    "đùa thôi",
    "nói đùa",
    "đùa với",
    "đùa rằng",
    "giả sử",
    "ví dụ cũ",
    "như ví dụ cũ",
    "thông tin cũ",
    "nghề cũ",
    "đừng nói",
    "đừng lấy nó làm",
    "không phải nơi ở",
    "không phải nghề",
)

_LOCATION_NEG_OR_TEMP_CUES = (
    "không còn ở",
    "không sống ở",
    "không ở",
    "không phải nơi ở",
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "công tác",
    "du lịch",
    "ghé qua",
    "lúc đầu",
    "trước đó",
    "trước đây",
    "từng ở",
    "ví dụ cũ",
    "nếu sau này",
    "đừng lấy",
    "bỏ qua",
)

_PROFESSION_NEG_CUES = (
    "không còn làm",
    "không còn là",
    "không làm",
    "không phải",
    "đừng nói",
    "thông tin cũ",
    "nghề cũ",
    "câu đùa",
    "đùa với",
    "đùa rằng",
    "đùa thôi",
    "hay là chuyển sang",
    "từng làm",
    "trước đây làm",
)

_HEDGING_CUES = (
    "có lẽ",
    "hình như",
    "chắc là",
    "không chắc",
    "nghe nói",
    "có thể mình sẽ",
    "đang cân nhắc",
    "chắc sẽ",
    "tạm đoán",
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "đúng",
    "sai",
    "lại",
    "thêm",
    "được",
    "cho",
    "nhiều",
    "rất",
    "quá",
    "bài",
    "hết",
    "nổi",
    "sao",
    "gì",
    "mất",
    "quen",
    "người",
    "chậm",
    "nhanh",
    "tốt",
    "rõ",
    "khó",
    "dễ",
    "mờ",
    "phiền",
    "lo",
    "lộ",
    "cũng",
    "nên",
    "user",
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,|;|\bnhưng\b|\bchứ\b|\btuy nhiên\b|\bdù\b|\btrong khi\b)",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _clean_value(value: str) -> str:
    cleaned = normalize_text(value)
    cleaned = cleaned.strip(" .,:;!?\"'()[]")
    return cleaned


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    folded = _fold(s)
    if any(cue in folded for cue in _QUESTION_CUES):
        # Allow declarative sentences that merely talk about future questions
        # unless the sentence itself is asking or requesting recall.
        if re.search(r"^(?:bạn|hãy|nhắc lại|tóm tắt|nếu ai đó|nếu phải chọn|hiện tại mình|mình tên|tên mình|đồ uống và món ăn|món ăn yêu thích của mình là gì)", folded):
            return True
        if any(q in folded for q in ("phải không", "đúng không", "không nhỉ", "là gì", "tên gì", "ở đâu", "nghề gì", "con gì", "đâu mới là", "thử nhớ lại xem")):
            # Exclude declarative statements like "nếu nhắc lại nơi ở thì nhớ..."
            if not re.search(r"\b(?:đính chính|cập nhật|chuyển sang|đang sống ở|mình ở|mình làm|tên là)\b", folded):
                return True
    return False


def _clause_confidence(clause: str, base: float = 0.92) -> float:
    folded = _fold(clause)
    if any(cue in folded for cue in _HEDGING_CUES):
        return 0.45
    if any(cue in folded for cue in ("đính chính", "cập nhật", "không còn", "chuyển sang", "nhắc lại lần cuối")):
        return min(0.98, max(base, 0.96))
    return base


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length.

    Returns 0 for empty/whitespace-only text and a positive int (~len/4) otherwise.
    """

    if not text:
        return 0
    cleaned = text.strip()
    if not cleaned:
        return 0
    return int((len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles with path containment."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        raw = unicodedata.normalize("NFC", user_id).strip()
        if not raw or raw in {".", ".."}:
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        if any(sep in raw for sep in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe user_id containing path characters: {user_id!r}")

        if _SAFE_SIMPLE_USER_RE.fullmatch(raw):
            folder_name = raw
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "_", raw.casefold()).strip("_") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
            folder_name = f"{slug[:40]}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / folder_name / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir for user_id={user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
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
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return int(path.stat().st_size)

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts stored in `User.md`."""

        content = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in content.splitlines():
            match = _PROFILE_LINE_RE.match(line.strip())
            if not match:
                continue
            key = match.group(1) or match.group(2)
            value = _clean_value(match.group(3))
            if key and value:
                parsed[key] = value
        return parsed

    def fact_metadata(self, user_id: str) -> dict[str, dict[str, object]]:
        """Read optional decay metadata comments (`updated`, `hits`) stored in `User.md`."""

        content = self.read_text(user_id)
        meta: dict[str, dict[str, object]] = {}
        for match in _DECAY_META_RE.finditer(content):
            key, updated_iso, hits_str = match.group(1), match.group(2), match.group(3)
            meta[key] = {"updated": updated_iso, "hits": int(hits_str)}
        return meta

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        *,
        timestamp: datetime | None = None,
        track_decay: bool = False,
    ) -> Path | None:
        """Merge extracted facts into `User.md` (replacing stale values on correction)."""

        if not updates:
            return None

        existing = self.facts(user_id)
        meta = self.fact_metadata(user_id) if track_decay else {}
        now_iso = (timestamp or datetime.now(timezone.utc)).isoformat()

        changed = False
        for key, raw_value in updates.items():
            value = _clean_value(raw_value)
            if not value:
                continue
            if key in {"interests", "response_style"} and key in existing:
                merged = _merge_multi_value(existing[key], value, max_items=6)
                if merged != existing[key]:
                    existing[key] = merged
                    changed = True
            else:
                if existing.get(key) != value:
                    existing[key] = value
                    changed = True
            if track_decay:
                prev_hits = int(meta.get(key, {}).get("hits", 0))
                meta[key] = {"updated": now_iso, "hits": prev_hits + 1}
                changed = True

        if not existing:
            return None
        if not changed and self.path_for(user_id).exists():
            return self.path_for(user_id)

        return self.write_text(user_id, _render_profile_markdown(user_id, existing, meta if track_decay else None))

    def apply_decay(
        self,
        user_id: str,
        *,
        now: datetime,
        max_age_days: float = 30.0,
        min_hits_to_keep: int = 2,
        protected_fields: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Bonus B2: prune stale, low-frequency facts older than `max_age_days`.

        Facts in `protected_fields` or reinforced at least `min_hits_to_keep` times
        survive decay. Returns the list of removed fact keys.
        """

        existing = self.facts(user_id)
        meta = self.fact_metadata(user_id)
        if not existing or not meta:
            return []

        cutoff = now - timedelta(days=max_age_days)
        removed: list[str] = []
        for key in list(existing.keys()):
            if key in protected_fields:
                continue
            info = meta.get(key)
            if not info:
                continue
            try:
                updated_at = datetime.fromisoformat(str(info["updated"]))
            except ValueError:
                continue
            if updated_at.tzinfo is None and now.tzinfo is not None:
                updated_at = updated_at.replace(tzinfo=now.tzinfo)
            hits = int(info.get("hits", 1))
            if updated_at < cutoff and hits < min_hits_to_keep:
                del existing[key]
                meta.pop(key, None)
                removed.append(key)

        if removed:
            self.write_text(user_id, _render_profile_markdown(user_id, existing, meta))
        return removed


def _merge_multi_value(old: str, new: str, max_items: int = 6) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"[,;]+", f"{old}, {new}"):
        item = _clean_value(chunk)
        if not item:
            continue
        folded = _fold(item)
        if folded in seen:
            continue
        # Skip if already fully covered by an existing longer phrase
        if any(folded in prev for prev in seen):
            continue
        # Replace shorter phrase if new item is strictly more descriptive and contains it
        replaced = False
        for idx, existing_item in enumerate(parts):
            existing_fold = _fold(existing_item)
            if existing_fold in folded and len(item) <= len(existing_item) + 45:
                parts[idx] = item
                seen.discard(existing_fold)
                seen.add(folded)
                replaced = True
                break
        if not replaced:
            parts.append(item)
            seen.add(folded)
    return ", ".join(parts[:max_items])


def _render_profile_markdown(
    user_id: str,
    facts: dict[str, str],
    meta: dict[str, dict[str, object]] | None = None,
) -> str:
    ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [k for k in facts if k not in PROFILE_FIELDS]
    lines = [f"# User Profile ({user_id})", ""]
    for key in ordered_keys:
        label = PROFILE_FIELDS.get(key, key)
        lines.append(f"- **{label}** ({key}): {facts[key]}")
    if meta:
        lines.append("")
        for key in ordered_keys:
            if key in meta:
                lines.append(f"<!-- meta:{key}|updated={meta[key]['updated']}|hits={meta[key]['hits']} -->")
    return "\n".join(lines).strip() + "\n"


def _extract_name(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    if any(cue in folded for cue in ("câu đùa", "giả sử", "ví dụ")):
        return None

    # Direct first-person name introduction
    patterns = (
        r"(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?([A-ZÀ-Ỹ][\wÀ-ỹ-]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ-]*){0,3})",
        r"tên\s+(?:của\s+)?(?:mình|tôi)\s+là\s+([A-ZÀ-Ỹ][\wÀ-ỹ-]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ-]*){0,3})",
        r"(?:nhắc lại[^:\n]{0,30}:\s*|thứ nhất,\s*)tên\s+(?:mình\s+là\s+|là\s+)?([A-ZÀ-Ỹ][\wÀ-ỹ-]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ-]*){0,3})",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        # Ensure we didn't match a pet's name
        prefix = _fold(sentence[max(0, match.start() - 25) : match.start()])
        if any(pet_word in prefix for pet_word in ("corgi", "chó", "mèo", "bé ", "con ", "thú cưng")):
            continue
        candidate = _clean_value(match.group(1))
        # Trim trailing stop words accidentally captured if capitalized or attached
        candidate = re.split(r"\b(?:và|hiện|đang|ở|nghề|làm|nhưng|chứ)\b", candidate, maxsplit=1, flags=re.IGNORECASE)[0]
        candidate = _clean_value(candidate)
        if candidate and _fold(candidate) not in {"gì", "là", "mình", "tôi"}:
            return candidate, _clause_confidence(sentence, 0.95)
    return None


def _extract_location(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    if any(cue in folded for cue in ("đừng lấy nó làm nơi ở", "không phải nơi ở hiện tại", "ví dụ cũ")):
        return None

    # 1. Explicit correction pattern: "cập nhật/chuyển/đổi (nơi ở) từ X sang/về Y"
    update_match = re.search(
        r"(?:cập nhật|chuyển|đổi)\s+(?:nơi ở\s+)?(?:(?:từ|khỏi)\s+[^,\.;\n]{1,30}\s+)?(?:sang|về|tới|đến)\s+(?:(sống\s+ở|ở)\s+)?([^,\.;!?\n]{2,40})",
        sentence,
        re.IGNORECASE,
    )
    if update_match:
        has_loc_prep = bool(update_match.group(1)) or "nơi ở" in folded
        target_chunk = update_match.group(2)
        locs = find_known_locations(target_chunk)
        if locs:
            return locs[0][0], _clause_confidence(sentence, 0.98)
        # Fallback for city/place outside KNOWN_LOCATIONS only when residence cue is explicit
        if has_loc_prep:
            cap_match = re.match(r"([A-ZÀ-Ỹ][\wÀ-ỹ-]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ-]*){0,3})", target_chunk.strip())
            if cap_match:
                return _clean_value(cap_match.group(1)), _clause_confidence(sentence, 0.95)

    # 2. Clause-level analysis
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    best: tuple[str, float] | None = None
    residence_cue_re = re.compile(
        r"\b(?:mình\s+(?:hiện\s+)?(?:đang\s+|vẫn\s+)?(?:sống\s+ở|sống\s+tại|ở\s+tại|ở|làm\s+việc\s+ở)|"
        r"hiện\s+(?:đang\s+)?(?:sống\s+ở|ở)|"
        r"nơi\s+ở\s+(?:hiện\s+tại\s+)?(?:của\s+mình\s+)?(?:là|đang\s+là)|"
        r"tôi\s+(?:đang\s+|vẫn\s+)?(?:sống\s+ở|ở))\b",
        re.IGNORECASE,
    )

    for clause in clauses:
        c_fold = _fold(clause)
        if any(neg in c_fold for neg in _LOCATION_NEG_OR_TEMP_CUES):
            continue
        if not residence_cue_re.search(clause):
            continue
        locs = find_known_locations(clause)
        if locs:
            # Take the location mentioned after the residence cue
            cue_pos = residence_cue_re.search(clause).start()
            after = [loc for loc, pos in locs if pos >= cue_pos]
            chosen = after[0] if after else locs[-1][0]
            best = (chosen, _clause_confidence(clause, 0.93))
            continue

        # Fallback for locations not listed in KNOWN_LOCATIONS
        fb = re.search(
            r"(?:sống\s+ở|sống\s+tại|ở\s+tại|nơi\s+ở\s+hiện\s+tại\s+là)\s+([A-ZÀ-Ỹ][\wÀ-ỹ-]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ-]*){0,3})",
            clause,
        )
        if fb:
            best = (_clean_value(fb.group(1)), _clause_confidence(clause, 0.90))

    return best


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    if any(cue in folded for cue in ("câu đùa", "đùa với", "đùa rằng", "đùa thôi")) and "nghề" not in folded:
        return None

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    best: tuple[str, float] | None = None

    transition_re = re.compile(
        r"(?:chuyển\s+sang|đổi\s+sang|sang\s+làm)\s+(?:làm\s+)?([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9/+\- ]{1,45})",
        re.IGNORECASE,
    )
    direct_re = re.compile(
        r"(?:(?:mình|tôi|và)\s+(?:hiện\s+)?(?:đang\s+|vẫn\s+)?làm|"
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+là|hiện\s+là|là)|"
        r"(?:^|[:,]\s*)nghề\s+(?!nghiệp\b))\s*([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9/+\- ]{1,45})",
        re.IGNORECASE,
    )
    stop_re = re.compile(
        r"\b(?:cho|tại|ở|từ|với|nữa|nhé|nha|vì|để|nhưng|chứ|và|mà|nên|khi|trong|về|thì|không)\b",
        re.IGNORECASE,
    )

    for clause in clauses:
        c_fold = _fold(clause)
        if any(neg in c_fold for neg in _PROFESSION_NEG_CUES):
            continue

        match = transition_re.search(clause) or direct_re.search(clause)
        if not match:
            continue

        raw_job = stop_re.split(match.group(1), maxsplit=1)[0]
        job = _clean_value(raw_job)
        job_fold = _fold(job)
        if not job or len(job) < 3:
            continue
        first_word = job_fold.split()[0]
        if first_word in _NON_PROFESSION_PREFIXES or first_word in {"nghiệp", "cũ", "mới", "hiện"}:
            continue
        # Avoid capturing locations after "chuyển sang sống ở Huế"
        if job_fold.startswith(("sống ", "ở ")) or find_known_locations(job):
            continue
        # Avoid meta phrases like "nghề cũ" or "nghề mới"
        if job_fold in {"cũ", "mới", "gì", "này", "đó", "nghiệp", "nghiệp mới", "nghiệp hiện tại"}:
            continue

        base_conf = 0.96 if transition_re.search(clause) else 0.92
        best = (job, _clause_confidence(clause, base_conf))

    return best


def _extract_favorite_drink(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    if any(cue in folded for cue in ("câu đùa", "đừng")):
        return None

    patterns = (
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,\.;!?\n]+)",
        r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:thích\s+uống|vẫn\s+uống|hay\s+uống)\s+([^,\.;!?\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            drink = re.split(r"\b(?:như cũ|nhưng|mỗi ngày|vì|để|khi)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            drink = _clean_value(drink)
            if drink and _fold(drink) not in {"gì", "nhiều", "ít"}:
                return drink, _clause_confidence(sentence, 0.93)

    # Also detect explicit drink mentioned inside "mình thích ..."
    drink_re = re.search(
        r"\b(cà phê(?:\s+[\wÀ-ỹ]+){0,3}|trà(?:\s+[\wÀ-ỹ]+){0,3}|matcha(?:\s+[\wÀ-ỹ]+){0,2}|latte|espresso|nước ép(?:\s+[\wÀ-ỹ]+){0,2})\b",
        sentence,
        re.IGNORECASE,
    )
    if drink_re and re.search(r"\b(?:thích|yêu thích)\b", folded):
        return _clean_value(drink_re.group(1)), _clause_confidence(sentence, 0.85)
    return None


def _extract_favorite_food(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    if any(cue in folded for cue in ("câu đùa", "đừng")):
        return None

    patterns = (
        r"món(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,\.;!?\n]+)",
        r"món\s+ruột(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,\.;!?\n]+)",
        r"(?:mình|tôi)\s+thích\s+ăn\s+([^,\.;!?\n]+)",
        r"(?:mình|tôi)\s+ăn\s+([^,\.;!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            food = re.split(r"\b(?:nhưng|vì|khi|mỗi)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            food = _clean_value(food)
            if food and _fold(food) not in {"gì", "nhiều", "ít"}:
                return food, _clause_confidence(sentence, 0.93)
    return None


def _extract_pet(sentence: str) -> tuple[str, float] | None:
    patterns = (
        r"(?:mình|tôi)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^,\.;!?\n]+)",
        r"thú\s+cưng(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,\.;!?\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            pet = re.split(r"\b(?:vì|nhưng|ở|từ)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            pet = _clean_value(pet)
            if pet and _fold(pet) not in {"con gì", "gì"}:
                return pet, _clause_confidence(sentence, 0.93)
    return None


def _extract_response_style(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    style_trigger = any(
        cue in folded
        for cue in (
            "style trả lời",
            "kiểu trả lời",
            "câu trả lời",
            "trả lời ngắn",
            "trả lời thành",
            "trả lời theo",
            "giải thích ngắn",
            "cách giải thích",
            "cách trình bày",
        )
    )
    if not style_trigger:
        return None
    if any(cue in folded for cue in ("nhớ luôn style", "hỏi lại về style", "như mình từng nhắc", "gồm tên")):
        # Still allow if the sentence itself specifies explicit style descriptors
        if not any(d in folded for d in ("ngắn gọn", "3 bullet", "bullet", "ví dụ thực", "trade-off", "có cấu trúc")):
            return None

    descriptors: list[str] = []
    # Extract explicit phrase per positive clause (skip negated clauses like "không thích ... quá lan man")
    for clause in [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]:
        c_fold = _fold(clause)
        if any(neg in c_fold for neg in ("không thích", "đừng", "tránh")):
            continue
        explicit = re.search(
            r"(?:trả lời|giải thích|style\s+trả\s+lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên)?|câu\s+trả\s+lời(?:\s+theo\s+dạng)?)\s*[:\-]?\s*([^\.\n]{4,120})",
            clause,
            re.IGNORECASE,
        )
        if not explicit:
            continue
        snippet = _clean_value(explicit.group(1))
        snippet = re.split(r"\b(?:khi nói về|khi có thể|như mình từng nhắc|để|vì)\b", snippet, maxsplit=1, flags=re.IGNORECASE)[0]
        snippet = _clean_value(snippet)
        s_fold = _fold(snippet)
        # Keep only if it actually describes a style attribute
        if any(
            kw in s_fold
            for kw in ("ngắn", "bullet", "ví dụ", "rõ ý", "trade-off", "cấu trúc", "gọn", "số liệu", "thực tế", "thực chiến", "chi tiết", "định lượng")
        ):
            snippet = re.sub(r"^(?:theo\s+dạng|thành|là|muốn|hãy)\s+", "", snippet, flags=re.IGNORECASE).strip()
            if snippet and not s_fold.startswith("kỹ thuật"):
                descriptors.append(snippet)

    if not descriptors:
        return None

    # Combine concisely
    style_text = _clean_value(", ".join(descriptors))
    if len(style_text) > 140:
        style_text = style_text[:137].rstrip(" ,;") + "..."
    return style_text, _clause_confidence(sentence, 0.90)


def _extract_interests(sentence: str) -> tuple[str, float] | None:
    folded = _fold(sentence)
    if any(cue in folded for cue in ("câu trả lời", "markdown", "tin này", "kiểu khái quát", "thích so sánh")):
        return None

    patterns = (
        r"(?:mình|tôi)\s+(?:đang\s+)?quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^\.\n;!?]+)",
        r"(?:dài\s+hạn:\s*)?(?:mình|tôi)\s+(?:vẫn\s+)?thích\s+([^\.\n;!?]+)",
        r"(?:mình|tôi)\s+đang\s+(?:học\s+thêm|ôn\s+lại)\s+(?:về\s+)?([^\.\n;!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(r"\b(?:vì|để|hơn là|khi|chứ|nhưng|và cách trình bày|và cách giải thích)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        items = [
            _clean_value(part)
            for part in re.split(r",|\bvà\b", raw)
            if _clean_value(part)
        ]
        # Filter out non-interest filler or drinks/foods
        cleaned_items: list[str] = []
        for item in items:
            if_fold = _fold(item)
            if len(item) < 2 or len(item) > 50:
                continue
            if any(skip in if_fold for skip in ("cà phê", "trà", "ăn", "uống", "cách", "trả lời", "so sánh", "các câu", "kiểu")):
                continue
            cleaned_items.append(item)
        if cleaned_items:
            return ", ".join(cleaned_items[:5]), _clause_confidence(sentence, 0.88)
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts with confidence scores in [0.0, 1.0].

    Supports Bonus B1 (confidence threshold) while remaining deterministic offline.
    """

    if not message or not message.strip():
        return {}

    results: dict[str, tuple[str, float]] = {}
    extractors = (
        ("name", _extract_name),
        ("location", _extract_location),
        ("profession", _extract_profession),
        ("favorite_drink", _extract_favorite_drink),
        ("favorite_food", _extract_favorite_food),
        ("pet", _extract_pet),
        ("response_style", _extract_response_style),
        ("interests", _extract_interests),
    )

    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        for field_name, extractor in extractors:
            extracted = extractor(sentence)
            if not extracted:
                continue
            value, conf = extracted
            if not value:
                continue
            if field_name in {"interests", "response_style"} and field_name in results:
                prev_val, prev_conf = results[field_name]
                results[field_name] = (_merge_multi_value(prev_val, value, max_items=6), max(prev_conf, conf))
            else:
                prev = results.get(field_name)
                if prev is None or conf >= prev[1] - 0.05:
                    results[field_name] = (value, conf)

    return results


def extract_profile_updates(
    message: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, str]:
    """Convert raw user text into stable profile facts above `confidence_threshold`."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, confidence) in scored.items()
        if confidence >= confidence_threshold
    }


def _compact_snippet(text: str, max_chars: int = 110) -> str:
    cleaned = normalize_text(text)
    if not cleaned:
        return ""
    first_sentence = split_sentences(cleaned)[0] if split_sentences(cleaned) else cleaned
    snippet = first_sentence if len(first_sentence) <= max_chars else first_sentence[: max_chars - 3].rstrip() + "..."
    return snippet


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded, fact-preserving compact summary of older messages.

    - Pins stable extracted profile facts at the top so repeated compactions do not lose them.
    - Carries forward facts and recent topic bullets from prior summary entries.
    - Deduplicates repeated boilerplate snippets so summary stays compact on long threads.
    """

    if not messages:
        return ""

    pinned_facts: dict[str, str] = {}
    topics: list[str] = []
    seen_topic_keys: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            for raw_line in content.splitlines():
                line = raw_line.strip()
                if line.startswith("Facts:"):
                    body = line[len("Facts:") :].strip()
                    for pair in body.split(";"):
                        if "=" in pair:
                            k, v = pair.split("=", 1)
                            k, v = k.strip(), _clean_value(v)
                            if k and v:
                                pinned_facts[k] = v
                elif line.startswith("- "):
                    item = line[2:].strip()
                    key = _fold(item[:40])
                    if item and key not in seen_topic_keys:
                        topics.append(item)
                        seen_topic_keys.add(key)
            continue

        if role == "user":
            updates = extract_profile_updates(content)
            for k, v in updates.items():
                if k in {"interests", "response_style"} and k in pinned_facts:
                    pinned_facts[k] = _merge_multi_value(pinned_facts[k], v, max_items=4)
                else:
                    pinned_facts[k] = v

            snippet = _compact_snippet(content, max_chars=100)
            if snippet:
                dedup_key = _fold(snippet[:40])
                if dedup_key not in seen_topic_keys:
                    topics.append(snippet)
                    seen_topic_keys.add(dedup_key)

    lines: list[str] = []
    if pinned_facts:
        ordered = [k for k in PROFILE_FIELDS if k in pinned_facts] + [k for k in pinned_facts if k not in PROFILE_FIELDS]
        fact_pairs = [f"{k}={pinned_facts[k]}" for k in ordered]
        lines.append("Facts: " + "; ".join(fact_pairs))

    if max_items > 0 and topics:
        for topic in topics[-max_items:]:
            lines.append(f"- {topic}")

    if not lines:
        # Fallback if messages only contained assistant text
        fallback = _compact_snippet(str(messages[-1].get("content", "")), max_chars=100)
        if fallback:
            lines.append(f"- {fallback}")

    return "\n".join(lines).strip()


@dataclass
class CompactMemoryManager:
    """Thread-scoped short-term memory with automatic compaction above `threshold_tokens`."""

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

    def _context_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(entry) > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            to_summarize: list[dict[str, str]] = []
            prev_summary = str(entry["summary"]).strip()
            if prev_summary:
                to_summarize.append({"role": "summary", "content": prev_summary})
            to_summarize.extend(older)

            entry["summary"] = summarize_messages(to_summarize)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
