from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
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

DEFAULT_EXTRACTION_CONFIDENCE = 0.7
_ADDITIVE_FIELDS = {"response_style", "interests"}
_CORE_PROTECTED_FIELDS = frozenset(PROFILE_FIELDS.keys())

_QUESTION_PATTERNS = re.compile(
    r"(?:"
    r"\?\s*$|"
    r"\b(?:là gì|tên gì|ở đâu|con gì|nghề gì|như thế nào|ra sao|phải không|đúng không|hay không)\b|"
    r"\bcó\s+[^,.;!?]{1,40}\s+không\b|"
    r"\bcòn\s+[^,.;!?]{1,35}\s+không\b|"
    r"\bbiết\s+[^,.;!?]{1,35}\s+không\b|"
    r"\bđâu\s+mới\s+là\b"
    r")",
    re.IGNORECASE,
)

_RECALL_PROMPT_PREFIX = re.compile(
    r"^(?:sang\s+thread\s+mới[^,]*,\s*)?(?:bạn\s+có\s+thể\s+|hãy\s+|thử\s+)?"
    r"(?:nhắc\s+lại(?:\s+giúp\s+mình)?|tóm\s+tắt\s+ngắn(?:\s+gọn)?\s+về\s+mình|mô\s+tả\s+ngắn\s+gọn\s+mình)",
    re.IGNORECASE,
)

_SENTENCE_NOISE_PATTERNS = re.compile(
    r"(?:"
    r"\bđùa\s+với\s+đồng\s+nghiệp\b|"
    r"\bnhắc\s+lại\s+[^.]{0,40}\s+như\s+ví\s+dụ\s+cũ\b|"
    r"\bđừng\s+lấy\s+nó\s+làm\b"
    r")",
    re.IGNORECASE,
)

_CLAUSE_NEGATION_OR_NOISE = re.compile(
    r"(?:"
    r"\bchỉ\s+là\s+câu\s+đùa\b|"
    r"\bcâu\s+đùa\b|"
    r"\bnói\s+đùa\b|"
    r"\bchỉ\s+đùa\b|"
    r"\bnơi\s+(?:mình\s+)?(?:vừa\s+)?(?:bay\s+ra\s+|đi\s+)?họp\b|"
    r"\bchỉ\s+là\s+nơi\b|"
    r"\bbay\s+ra\s+họp\b|"
    r"\bđi\s+công\s+tác\b|"
    r"\bghé\s+thăm\b|"
    r"\bkhông\s+còn\b|"
    r"\bkhông\s+sống\s+ở\b|"
    r"\bkhông\s+ở\b|"
    r"\bkhông\s+phải\b|"
    r"\bđừng\s+nói\b|"
    r"\bđừng\s+lấy\b|"
    r"\bthông\s+tin\s+cũ\b|"
    r"\bví\s+dụ\s+cũ\b|"
    r"\blúc\s+đầu\s+(?:mình|tôi)\s+nói\b|"
    r"\btrước\s+(?:đây|đó)\s+(?:mình|tôi|có)\b|"
    r"\btừng\s+(?:ở|làm|sống)\b"
    r")",
    re.IGNORECASE,
)

_HEDGE_PATTERNS = re.compile(
    r"\b(?:có\s+lẽ|hình\s+như|chắc\s+là|biết\s+đâu|đang\s+cân\s+nhắc|dự\s+định|có\s+khi|chưa\s+chắc)\b",
    re.IGNORECASE,
)

_ROLE_KEYWORDS = re.compile(
    r"\b(?:"
    r"engineer|developer|scientist|researcher|manager|designer|architect|analyst|"
    r"consultant|specialist|lead|intern|devops|mlops|sre|qa|tester|"
    r"kỹ\s+sư|lập\s+trình\s+viên|nhà\s+nghiên\s+cứu|giảng\s+viên|giáo\s+viên|"
    r"bác\s+sĩ|dược\s+sĩ|kiến\s+trúc\s+sư|chuyên\s+viên|quản\s+lý|nhân\s+viên|sinh\s+viên"
    r")\b",
    re.IGNORECASE,
)

_DRINK_KEYWORDS = re.compile(
    r"\b(?:cà\s+phê[^,.;!?\n]*|trà\s+[^,.;!?\n]*|matcha[^,.;!?\n]*|bạc\s+xỉu[^,.;!?\n]*|"
    r"sinh\s+tố[^,.;!?\n]*|nước\s+ép[^,.;!?\n]*|cacao[^,.;!?\n]*|americano[^,.;!?\n]*|latte[^,.;!?\n]*)",
    re.IGNORECASE,
)

_CLAUSE_SPLITTER = re.compile(
    r"\s*(?:"
    r";|—|"
    r"\bchứ\b|\bnhưng\b|\bdù\b|\bmặc\s+dù\b|"
    r",\s*(?=(?:giờ|bây\s+giờ|hiện|nay|đã|chuyển|thực\s+ra|vẫn|mình|tôi|nghề|nơi|style|còn|tương\s+tự|ngoài\s+ra|thứ\s+(?:nhất|hai|ba)|không\s+(?:còn|sống|ở|phải))\b)"
    r")\s*",
    re.IGNORECASE,
)

_META_PATTERN = re.compile(r"<!--\s*profile_meta:(\{.*?\})\s*-->", re.DOTALL)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length.

    Why: Both Baseline and Advanced agents plus CompactMemoryManager must share an
    identical, zero-dependency estimator so prompt-load comparisons remain fair offline.
    """

    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent per-user Markdown storage for `User.md` with path containment and decay support.

    Why: Isolating each user into a sanitized subdirectory prevents cross-user leakage
    and directory traversal while keeping profile state human-readable on disk.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Resolve a safe, collision-free `User.md` path confined inside `root_dir`."""

        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string.")
        cleaned = unicodedata.normalize("NFC", user_id).strip()
        if (
            not cleaned
            or cleaned in {".", ".."}
            or ".." in cleaned
            or "/" in cleaned
            or "\\" in cleaned
            or ":" in cleaned
            or "\x00" in cleaned
        ):
            raise ValueError(f"Unsafe user_id rejected: {user_id!r}")

        if re.fullmatch(r"[a-z0-9_-]+", cleaned) and "__" not in cleaned:
            folder_name = cleaned
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "-", cleaned.casefold()).strip("-") or "user"
            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:10]
            folder_name = f"{slug}__{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = self.root_dir / folder_name / "User.md"
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        """Read UTF-8 content of `User.md`, returning empty string if not yet created."""

        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        with open(path, "r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def write_text(self, user_id: str, content: str) -> Path:
        """Write exact UTF-8 bytes to `User.md` without CRLF translation across OSes."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized_content = unicodedata.normalize("NFC", content)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(normalized_content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace exactly the first occurrence of `search_text` in `User.md`."""

        if not search_text:
            return False
        current = self.read_text(user_id)
        if not current or search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return exact byte size of `User.md` on disk, or 0 if absent."""

        path = self.path_for(user_id)
        if not path.is_file():
            return 0
        return path.stat().st_size

    def read_structured(self, user_id: str) -> tuple[dict[str, str], list[str], dict[str, dict[str, float | int]]]:
        """Parse structured facts, custom free-form lines, and decay metadata from `User.md`."""

        raw = self.read_text(user_id)
        if not raw.strip():
            return {}, [], {}

        meta: dict[str, dict[str, float | int]] = {}
        meta_match = _META_PATTERN.search(raw)
        if meta_match:
            try:
                loaded = json.loads(meta_match.group(1))
                if isinstance(loaded, dict):
                    meta = loaded
            except json.JSONDecodeError:
                meta = {}
            raw_without_meta = raw[: meta_match.start()] + raw[meta_match.end() :]
        else:
            raw_without_meta = raw

        label_to_key = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}
        facts: dict[str, str] = {}
        notes: list[str] = []

        for line in raw_without_meta.splitlines():
            stripped = line.strip()
            if not stripped or stripped in {"# User Profile", "## Facts", "## Notes"}:
                continue
            matched_fact = re.match(r"^-\s+([^:]+):\s*(.+)$", stripped)
            if matched_fact:
                label_part = matched_fact.group(1).strip()
                value_part = matched_fact.group(2).strip()
                key = label_to_key.get(label_part.casefold())
                if key:
                    facts[key] = value_part
                    continue
            notes.append(line)
        return facts, notes, meta

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        *,
        turn_index: int = 0,
        confidences: dict[str, float] | None = None,
    ) -> Path | None:
        """Merge extracted facts into `User.md`, overwriting single-value slots on correction.

        Why: Overwriting mutually exclusive slots (`location`, `profession`, `name`) ensures
        stale facts are physically removed from disk rather than lingering alongside corrections.
        """

        if not updates:
            return None

        facts, notes, meta = self.read_structured(user_id)
        conf_map = confidences or {}

        for key, new_val in updates.items():
            cleaned_val = normalize_text(new_val)
            if not cleaned_val:
                continue
            if key in _ADDITIVE_FIELDS and key in facts:
                facts[key] = _merge_additive_values(facts[key], cleaned_val)
            else:
                facts[key] = cleaned_val

            prev_entry = meta.get(key, {})
            prev_hits = int(prev_entry.get("hits", 0))
            meta[key] = {
                "turn": int(turn_index),
                "hits": prev_hits + 1,
                "confidence": round(float(conf_map.get(key, 1.0)), 2),
            }

        return self._write_structured(user_id, facts, notes, meta)

    def apply_decay(
        self,
        user_id: str,
        *,
        current_turn: int,
        max_idle_turns: int,
        min_hits_to_keep: int = 2,
        protect_core_fields: bool = True,
    ) -> list[str]:
        """Evict unreinforced stale facts exceeding `max_idle_turns` (Bonus B2).

        Why: Long-lived profiles accumulate one-off preferences over time; deterministic
        turn/frequency decay bounds memory growth while exposing the recall vs retention trade-off.
        """

        if max_idle_turns <= 0:
            return []
        facts, notes, meta = self.read_structured(user_id)
        if not facts:
            return []

        removed: list[str] = []
        for key in list(facts.keys()):
            if protect_core_fields and key in _CORE_PROTECTED_FIELDS:
                continue
            entry = meta.get(key, {"turn": 0, "hits": 1})
            age = current_turn - int(entry.get("turn", 0))
            hits = int(entry.get("hits", 1))
            if age > max_idle_turns and hits < min_hits_to_keep:
                removed.append(key)
                facts.pop(key, None)
                meta.pop(key, None)

        if removed:
            self._write_structured(user_id, facts, notes, meta)
        return removed

    def _write_structured(
        self,
        user_id: str,
        facts: dict[str, str],
        notes: list[str],
        meta: dict[str, dict[str, float | int]],
    ) -> Path:
        lines: list[str] = ["# User Profile", "", "## Facts"]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
            k for k in facts if k not in PROFILE_FIELDS
        ]
        for key in ordered_keys:
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- {label}: {facts[key]}")

        if notes:
            lines.extend(["", "## Notes", *notes])

        if meta:
            compact_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
            lines.extend(["", f"<!-- profile_meta:{compact_meta} -->"])

        return self.write_text(user_id, "\n".join(lines) + "\n")


def _merge_additive_values(existing: str, incoming: str) -> str:
    """Combine multi-valued traits (`interests`, `response_style`) without duplicating phrases."""

    parts = [p.strip(" .") for p in re.split(r",\s*|\s+và\s+", existing) if p.strip(" .")]
    new_parts = [p.strip(" .") for p in re.split(r",\s*|\s+và\s+", incoming) if p.strip(" .")]
    seen = {p.casefold() for p in parts}
    for item in new_parts:
        folded = item.casefold()
        if folded and folded not in seen:
            parts.append(item)
            seen.add(folded)
    return ", ".join(parts[:8])


def _is_question_or_recall_prompt(sentence: str) -> bool:
    """Return True when a sentence asks a question or requests recall without asserting facts."""

    folded = sentence.casefold()
    if _QUESTION_PATTERNS.search(folded):
        return True
    if _RECALL_PROMPT_PREFIX.search(folded) and "lần cuối" not in folded and "là mình" not in folded:
        return True
    return False


def _clean_value(raw: str) -> str:
    value = normalize_text(raw).strip(" ,.;:!?\"'()[]")
    value = re.sub(
        r"\s+(?:nhé|nha|ạ|nhỉ|giúp\s+mình|không\s+đổi|như\s+cũ|nữa\s+nhé|nữa)$",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return value.strip(" ,.;:!?")


def _extract_location_from_clause(clause: str) -> str | None:
    """Extract a valid residence location from an affirmative clause."""

    transition = re.search(
        r"(?:cập\s+nhật|chuyển|đổi)\s+từ\s+[^,.;!?\n]+?\s+(?:sang|ra|vào|tới|đến|về)\s+(?:sống\s+ở\s+|ở\s+)?([^,.;!?\n]+)",
        clause,
        re.IGNORECASE,
    )
    if transition:
        tail = transition.group(1)
        locs = find_known_locations(tail)
        if locs:
            return locs[0][0]
        prop = re.match(r"([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})", normalize_text(tail))
        if prop:
            return _clean_value(prop.group(1))

    res_match = re.search(
        r"(?:"
        r"nơi\s+ở\s+hiện\s+tại\s+(?:của\s+(?:mình|tôi)\s+)?là|"
        r"(?:mình|tôi)\s+(?:vẫn\s+|hiện\s+|đang\s+)?(?:sống\s+ở|cư\s+trú\s+(?:ở|tại)|định\s+cư\s+(?:ở|tại))|"
        r"(?:giờ\s+)?(?:mình|tôi)?\s*chuyển\s+(?:sang|ra|vào|tới|đến|về)(?:\s+sống)?(?:\s+ở|\s+tại)?|"
        r"(?:mình|tôi)\s+(?:vẫn\s+|hiện\s+|đang\s+)ở|"
        r"\bhiện\s+(?:đang\s+)?ở|"
        r"(?:mình|tôi)\s+ở|"
        r"đang\s+làm\s+việc\s+ở"
        r")\s+([^,.;!?\n]+)",
        clause,
        re.IGNORECASE,
    )
    if not res_match:
        return None

    tail = normalize_text(res_match.group(1))
    tail = re.split(
        r"\s+(?:và\s+đang|và\s+làm|cho\s+|để\s+|vài\s+tháng|trong\s+giai\s+đoạn|mỗi\s+ngày|chưa\s+chuyển|với\s+)",
        tail,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    known = find_known_locations(tail)
    if known and known[0][1] <= 8:
        return known[0][0]

    proper = re.match(r"^([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})", tail)
    if proper:
        candidate = _clean_value(proper.group(1))
        if candidate.casefold() not in {"nhà", "đó", "đây", "xa", "quán"}:
            return candidate
    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    """Extract current profession while avoiding generic 'làm việc / làm sạch' verb phrases."""

    explicit = re.search(
        r"(?:"
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+(?:mình|tôi))?(?:\s+thì)?\s+(?:vẫn\s+)?là|"
        r"công\s+việc\s+hiện\s+tại(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là|"
        r"(?:mình|tôi)\s+làm\s+nghề|"
        r"\bnghề(?!\s+nghiệp)\s+(?=[A-Za-zÀ-ỹĐđ])"
        r")\s*([^,.;!?\n]+)",
        clause,
        re.IGNORECASE,
    )
    if explicit:
        raw_role = re.split(
            r"\s+(?:cho\s+|tại\s+|ở\s+|với\s+|chứ\s+)",
            explicit.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        cleaned = _clean_value(raw_role)
        invalid_roles = {"gì", "nghiệp", "nghiệp hiện tại", "nghiệp mới", "cũ", "mới"}
        if cleaned and cleaned.casefold() not in invalid_roles and (
            "là" in explicit.group(0).casefold()
            or "làm nghề" in explicit.group(0).casefold()
            or _ROLE_KEYWORDS.search(cleaned)
        ):
            return cleaned

    implicit = re.search(
        r"(?:đang\s+làm|(?:giờ\s+)?(?:mình\s+|tôi\s+)?chuyển\s+sang(?:\s+làm)?|(?:mình|tôi)\s+làm)\s+([^,.;!?\n]+)",
        clause,
        re.IGNORECASE,
    )
    if implicit:
        raw_role = re.split(
            r"\s+(?:cho\s+|tại\s+|ở\s+|với\s+|chứ\s+|để\s+)",
            implicit.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        cleaned = _clean_value(raw_role)
        if cleaned and _ROLE_KEYWORDS.search(cleaned):
            return cleaned
    return None


def extract_profile_candidates(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate `(value, confidence)` pairs from raw user text (supports Bonus B1).

    Why: Separating candidate confidence scoring from threshold filtering allows callers
    to inspect uncertain vs explicit assertions and tune `confidence_threshold` empirically.
    """

    if not message or not message.strip():
        return {}

    candidates: dict[str, tuple[str, float]] = {}

    def record(key: str, value: str, confidence: float) -> None:
        cleaned = _clean_value(value)
        if not cleaned:
            return
        if key in _ADDITIVE_FIELDS and key in candidates:
            prev_val, prev_conf = candidates[key]
            if confidence >= prev_conf - 0.1:
                candidates[key] = (_merge_additive_values(prev_val, cleaned), max(prev_conf, confidence))
            return
        prev = candidates.get(key)
        if prev is None or confidence >= prev[1]:
            candidates[key] = (cleaned, confidence)

    for sentence in split_sentences(message):
        if not sentence or _is_question_or_recall_prompt(sentence):
            continue
        if _SENTENCE_NOISE_PATTERNS.search(sentence):
            continue

        sentence_hedged = bool(_HEDGE_PATTERNS.search(sentence))
        clauses = [c.strip() for c in _CLAUSE_SPLITTER.split(sentence) if c.strip()]

        for clause in clauses:
            if _CLAUSE_NEGATION_OR_NOISE.search(clause):
                continue
            hedged = sentence_hedged or bool(_HEDGE_PATTERNS.search(clause))
            base_conf = 0.45 if hedged else 0.92

            # 1. Name
            name_match = re.search(
                r"(?:(?:mình|tôi|em|anh|chị)\s+tên(?:\s+là)?|tên\s+(?:của\s+)?(?:mình|tôi)\s+là|\btên\s+là)\s+([^,.;!?\n]+)",
                clause,
                re.IGNORECASE,
            )
            if not name_match:
                name_match = re.search(
                    r"(?:^|:\s*|\bthứ\s+nhất\s*)\btên\s+([A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*){0,3})\b",
                    clause,
                )
            if name_match:
                candidate_name = _clean_value(name_match.group(1))
                invalid_names = {"mình", "tôi", "bạn", "gì", "ai", "phi hành gia", "nơi ở"}
                if candidate_name and candidate_name.casefold() not in invalid_names:
                    record("name", candidate_name, 0.45 if hedged else 0.95)

            # 2. Location
            loc = _extract_location_from_clause(clause)
            if loc:
                record("location", loc, base_conf)

            # 3. Profession
            prof = _extract_profession_from_clause(clause)
            if prof:
                record("profession", prof, base_conf)

            # 4. Favorite drink
            drink_match = re.search(
                r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi))?\s+là|(?:mình|tôi)\s+vẫn\s+uống)\s+([^,.;!?\n]+)",
                clause,
                re.IGNORECASE,
            )
            if drink_match:
                drink_val = re.split(r"\s+(?:như\s+cũ|mỗi\s+ngày)", drink_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
                record("favorite_drink", drink_val, base_conf)
            elif re.search(r"\b(?:mình|tôi)\s+(?:rất\s+)?thích\b", clause, re.IGNORECASE):
                bev = _DRINK_KEYWORDS.search(clause)
                if bev:
                    record("favorite_drink", bev.group(0), 0.45 if hedged else 0.86)

            # 5. Favorite food
            food_match = re.search(
                r"(?:món(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi))?\s+là|(?:mình|tôi)\s+(?:thích\s+ăn|ăn)\s+([^,.;!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột)",
                clause,
                re.IGNORECASE,
            )
            if food_match:
                raw_food = food_match.group(1) if food_match.lastindex else ""
                if not raw_food:
                    after_la = clause.split("là", 1)[-1]
                    raw_food = after_la
                record("favorite_food", raw_food, base_conf)
            else:
                alt_food = re.search(r"ăn\s+([^,.;!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", sentence, re.IGNORECASE)
                if alt_food:
                    record("favorite_food", alt_food.group(1), base_conf)

            # 6. Pet
            pet_match = re.search(
                r"(?:(?:mình|tôi|nhà\s+mình)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?|nhớ\s+con\s+|thú\s+cưng(?:\s+của\s+(?:mình|tôi))?\s+là\s+)([^,.;!?\n]+)",
                clause,
                re.IGNORECASE,
            )
            if pet_match:
                pet_val = re.split(r"\s+(?:vì\s+|dạo\s+này|hôm\s+nay)", pet_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
                record("pet", pet_val, base_conf)

            # 7. Response style
            style_match = re.search(
                r"(?:"
                r"(?:mình|tôi)\s+(?:vẫn\s+)?muốn\s+(?:bạn\s+)?(?:trả\s+lời|câu\s+trả\s+lời|style\s+trả\s+lời)\s+(?:theo\s+dạng\s+)?|"
                r"hãy\s+(?:giữ\s+câu\s+trả\s+lời|trả\s+lời)\s+|"
                r"style\s+trả\s+lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên)?\s*:\s*|"
                r"cách\s+giải\s+thích\s+"
                r")([^.;!?\n]+)",
                clause,
                re.IGNORECASE,
            )
            if style_match:
                style_val = re.split(r"\s+(?:khi\s+có\s+thể|hơn\s+là)", style_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
                if not re.search(r"\b(?:mình\s+thích\s+là\s+gì|như\s+thế\s+nào)\b", style_val, re.IGNORECASE):
                    record("response_style", style_val, 0.45 if hedged else 0.88)

            # 8. Technical interests
            interest_match = re.search(
                r"(?:(?:mình|tôi)\s+(?:vẫn\s+|đang\s+)?(?:quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)|học\s+thêm\s+về|ôn\s+lại)|"
                r"dài\s+hạn\s*:\s*(?:mình|tôi)\s+thích|(?:mình|tôi)\s+(?:vẫn\s+)?thích)\s+([^.;!?\n]+)",
                clause,
                re.IGNORECASE,
            )
            if interest_match:
                raw_int = interest_match.group(1)
                if not re.search(
                    r"\b(?:tin\s+này|kiểu\s+|cách\s+giải\s+thích|câu\s+trả\s+lời|chạy\s+bộ|markdown|so\s+sánh)\b",
                    raw_int,
                    re.IGNORECASE,
                ):
                    items = [x.strip() for x in re.split(r",\s*|\s+và\s+", raw_int) if x.strip()]
                    tech_items = [
                        x
                        for x in items
                        if not _DRINK_KEYWORDS.search(x)
                        and not re.search(r"\bcách\s+trình\s+bày\b", x, re.IGNORECASE)
                    ]
                    if tech_items:
                        record("interests", ", ".join(tech_items), 0.45 if hedged else 0.86)

    return candidates


def extract_profile_updates(
    message: str,
    min_confidence: float = DEFAULT_EXTRACTION_CONFIDENCE,
) -> dict[str, str]:
    """Convert raw user text into stable profile facts meeting `min_confidence`."""

    candidates = extract_profile_candidates(message)
    return {
        key: value
        for key, (value, confidence) in candidates.items()
        if confidence >= min_confidence
    }


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded summary preserving extracted facts plus condensed message snippets.

    Why: Pure truncation loses early identity facts after repeated compactions, whereas
    concatenating full messages fails to reduce prompt token load on long threads.
    """

    if not messages:
        return ""

    extracted_facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            updates = extract_profile_updates(content)
            for k, v in updates.items():
                if k in _ADDITIVE_FIELDS and k in extracted_facts:
                    extracted_facts[k] = _merge_additive_values(extracted_facts[k], v)
                else:
                    extracted_facts[k] = v

        short = content[:96].rstrip() + ("..." if len(content) > 96 else "")
        bullet = f"- {role}: {short}"
        folded = bullet.casefold()
        if folded not in seen_snippets:
            seen_snippets.add(folded)
            snippets.append(bullet)

    if max_items > 0 and len(snippets) > max_items:
        if max_items == 1:
            snippets = [snippets[-1]]
        else:
            head_count = max(1, max_items // 3)
            tail_count = max_items - head_count
            snippets = snippets[:head_count] + snippets[-tail_count:]

    sections: list[str] = []
    if extracted_facts:
        fact_str = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in extracted_facts.items())
        sections.append(f"[Facts] {fact_str}")
    if snippets:
        sections.append("[History]\n" + "\n".join(snippets))
    return "\n".join(sections).strip()


def _merge_summaries(previous_summary: str, older_messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Merge prior summary facts and history with newly evicted older messages."""

    preserved_facts: dict[str, str] = {}
    prior_bullets: list[str] = []
    label_to_key = {v.casefold(): k for k, v in PROFILE_FIELDS.items()}

    if previous_summary.strip():
        for line in previous_summary.splitlines():
            stripped = line.strip()
            if stripped.startswith("[Facts]"):
                payload = stripped[len("[Facts]") :].strip()
                for pair in payload.split(";"):
                    if ":" in pair:
                        lbl, val = pair.split(":", 1)
                        key = label_to_key.get(lbl.strip().casefold(), lbl.strip())
                        if val.strip():
                            preserved_facts[key] = val.strip()
            elif stripped.startswith("- "):
                prior_bullets.append(stripped)

    for msg in older_messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            for k, v in extract_profile_updates(content).items():
                if k in _ADDITIVE_FIELDS and k in preserved_facts:
                    preserved_facts[k] = _merge_additive_values(preserved_facts[k], v)
                else:
                    preserved_facts[k] = v

    fresh_summary = summarize_messages(older_messages, max_items=max_items)
    fresh_bullets = [
        line.strip()
        for line in fresh_summary.splitlines()
        if line.strip().startswith("- ")
    ]

    combined_bullets: list[str] = []
    seen: set[str] = set()
    for bullet in [*prior_bullets, *fresh_bullets]:
        folded = bullet.casefold()
        if folded not in seen:
            seen.add(folded)
            combined_bullets.append(bullet)

    if max_items > 0 and len(combined_bullets) > max_items:
        combined_bullets = [combined_bullets[0], *combined_bullets[-(max_items - 1) :]]

    sections: list[str] = []
    if preserved_facts:
        ordered = [k for k in PROFILE_FIELDS if k in preserved_facts] + [
            k for k in preserved_facts if k not in PROFILE_FIELDS
        ]
        fact_line = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {preserved_facts[k]}" for k in ordered)
        sections.append(f"[Facts] {fact_line}")
    if combined_bullets:
        sections.append("[History]\n" + "\n".join(combined_bullets))
    return "\n".join(sections).strip()


@dataclass
class CompactMemoryManager:
    """Manage per-thread recent message windows and bounded rolling summaries.

    Why: Long conversations otherwise cause O(N^2) cumulative prompt token growth;
    compacting evicted messages into a bounded summary reduces per-turn context to O(1).
    """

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
        """Append a message to `thread_id` and compact older messages if token threshold is exceeded."""

        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        summary: str = str(thread["summary"])

        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        total_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(m["content"]) for m in messages
        )

        if total_tokens > self.threshold_tokens and len(messages) > keep:
            if keep > 0:
                older = messages[:-keep]
                recent = messages[-keep:]
            else:
                older = list(messages)
                recent = []

            if older:
                thread["summary"] = _merge_summaries(summary, older, max_items=6)
                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        """Return isolated snapshot of `messages`, `summary`, and `compactions` for `thread_id`."""

        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return total number of compactions triggered in `thread_id`."""

        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
