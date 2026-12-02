from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text

_QUESTION_CHECK = re.compile(
    r"(?:\?\s*$|\b(?:là gì|tên gì|ở đâu|con gì|nghề gì|như thế nào|phải không|đúng không|hay không|"
    r"nhắc lại|tóm tắt|mô tả ngắn|biết\s+\S+\s+là\s+ai|đâu\s+mới\s+là)\b|"
    r"\b(?:có|còn)\s+[^,.;!?]{1,35}\s+không\b)",
    re.IGNORECASE,
)


def _requested_slots(question: str) -> list[str]:
    """Map Vietnamese recall questions to canonical `PROFILE_FIELDS` keys."""

    q = normalize_text(question).casefold()
    slots: list[str] = []
    mapping = (
        ("name", r"\b(?:tên|là\s+ai)\b"),
        ("location", r"\b(?:ở\s+đâu|nơi\s+ở|sống\s+ở|đang\s+sống|còn\s+ở|đang\s+ở)\b"),
        ("profession", r"\b(?:nghề|công\s+việc|làm\s+nghề)\b"),
        ("response_style", r"\b(?:style|kiểu\s+trả\s+lời|cách\s+trả\s+lời|trả\s+lời\s+mình\s+thích|trả\s+lời\s+như\s+thế\s+nào)\b"),
        ("interests", r"\b(?:mối\s+quan\s+tâm|quan\s+tâm|sở\s+thích\s+kỹ\s+thuật)\b"),
        ("favorite_drink", r"\b(?:đồ\s+uống|thức\s+uống|uống\s+gì)\b"),
        ("favorite_food", r"\b(?:món\s+ăn|món\s+yêu\s+thích|món\s+ruột|ăn\s+gì)\b"),
        ("pet", r"\b(?:nuôi\s+con\s+gì|nuôi\s+gì|thú\s+cưng|nuôi\s+bé\s+gì)\b"),
    )
    for key, pattern in mapping:
        if re.search(pattern, q):
            slots.append(key)
    return slots


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B (Advanced): combines recent thread state, persistent `User.md`, and compact memory.

    Why: Persisting stable facts per `user_id` enables cross-session recall after restarts,
    while `CompactMemoryManager` prevents unbounded prompt growth on long threads.
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        decay_max_idle_turns: int | None = None,
        decay_protect_core: bool = True,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_max_idle_turns = decay_max_idle_turns
        self.decay_protect_core = decay_protect_core

        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_provider_input_tokens: dict[str, int] = {}
        self._user_turn_counter: dict[str, int] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route turn execution between live provider mode and deterministic offline mode."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative user + assistant estimated tokens for `thread_id`."""

        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed for `thread_id`."""

        return self.thread_prompt_tokens.get(thread_id, 0)

    def provider_prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative live provider input tokens for `thread_id`."""

        return self.thread_provider_input_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        """Return current byte size of `User.md` for `user_id`."""

        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Return number of compactions performed in `thread_id`."""

        return self.compact_memory.compaction_count(thread_id)

    def _sync_profile_and_append_user(self, user_id: str, thread_id: str, message: str) -> None:
        """Extract high-confidence facts, persist to `User.md`, apply optional decay, and append user turn."""

        turn_idx = self._user_turn_counter.get(user_id, 0) + 1
        self._user_turn_counter[user_id] = turn_idx

        candidates = extract_profile_candidates(message)
        threshold = float(self.config.confidence_threshold)
        updates = {k: v for k, (v, conf) in candidates.items() if conf >= threshold}
        confs = {k: conf for k, (_, conf) in candidates.items() if conf >= threshold}

        if updates:
            self.profile_store.upsert_facts(
                user_id,
                updates,
                turn_index=turn_idx,
                confidences=confs,
            )

        if self.decay_max_idle_turns is not None:
            self.profile_store.apply_decay(
                user_id,
                current_turn=turn_idx,
                max_idle_turns=self.decay_max_idle_turns,
                protect_core_fields=self.decay_protect_core,
            )

        self.compact_memory.append(thread_id, "user", message)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline memory pipeline (CP3)."""

        self._sync_profile_and_append_user(user_id, thread_id, message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(thread_id, "assistant", reply_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "agent_tokens": turn_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Measure active turn context: `User.md` + compact summary + recent kept messages (counted once)."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary_text = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m.get("content", "")) for m in messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Synthesize deterministic answer from `User.md`, compact summary, and recent thread turns."""

        disk_facts, disk_notes, _ = self.profile_store.read_structured(user_id)
        ctx = self.compact_memory.context(thread_id)

        # Fallback thread-local facts only for keys absent from persistent User.md.
        combined_facts = dict(disk_facts)
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        for msg in messages[:-1]:
            if msg.get("role") == "user":
                for k, v in extract_profile_updates(
                    msg.get("content", ""),
                    min_confidence=self.config.confidence_threshold,
                ).items():
                    combined_facts.setdefault(k, v)

        normalized_msg = normalize_text(message)
        is_question = bool(_QUESTION_CHECK.search(normalized_msg))
        requested = _requested_slots(normalized_msg)

        if not is_question and not requested:
            return "Đã cập nhật hồ sơ và ghi nhớ thông tin của bạn."

        if requested:
            selected = [k for k in requested if k in combined_facts]
        else:
            selected = [k for k in PROFILE_FIELDS if k in combined_facts]

        if not selected:
            if disk_notes:
                return "Thông tin đã lưu: " + " ".join(n.strip() for n in disk_notes[:2])
            return "Hiện mình chưa có thông tin phù hợp trong hồ sơ của bạn."

        style_pref = combined_facts.get("response_style", "").casefold()
        items = [f"{PROFILE_FIELDS.get(k, k)}: {combined_facts[k]}" for k in selected]

        if "3 bullet" in style_pref:
            bullets: list[str] = []
            if len(items) <= 3:
                bullets = [f"- {item}" for item in items]
                while len(bullets) < 3:
                    bullets.append("- Ưu tiên cân bằng trade-off giữa recall và chi phí token.")
            else:
                bullets = [
                    f"- {items[0]}; {items[1]}",
                    f"- {'; '.join(items[2:-1])}" if len(items) > 3 else f"- {items[2]}",
                    f"- {items[-1]}",
                ]
            return "\n".join(bullets)

        if "bullet" in style_pref and len(items) >= 2:
            return "\n".join(f"- {item}" for item in items)

        return "; ".join(items) + "."

    def _maybe_build_langchain_agent(self):
        """Build a live provider chat model and bind `User.md` tools (Bonus B3)."""

        from langchain_core.tools import tool

        store = self.profile_store

        @tool
        def read_user_profile(user_id: str) -> str:
            """Read persistent User.md Markdown profile for the given user_id."""
            return store.read_text(user_id) or "(Hồ sơ trống)"

        @tool
        def edit_user_profile(user_id: str, search_text: str, replacement: str) -> str:
            """Edit one occurrence in User.md for user_id when explicitly correcting stored text."""
            changed = store.edit_text(user_id, search_text, replacement)
            return "Đã cập nhật User.md." if changed else "Không tìm thấy chuỗi cần sửa."

        model = build_chat_model(self.config.model)
        return {
            "model": model,
            "tools": [read_user_profile, edit_user_profile],
        }

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Execute live LLM turn backed by persistent `User.md` and `CompactMemoryManager`."""

        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        self._sync_profile_and_append_user(user_id, thread_id, message)

        profile_text = self.profile_store.read_text(user_id)
        # Strip internal HTML metadata comment before injecting into live LLM prompt.
        clean_profile = re.sub(r"<!--\s*profile_meta:.*?-->", "", profile_text, flags=re.DOTALL).strip()
        ctx = self.compact_memory.context(thread_id)
        summary_text = str(ctx.get("summary", "")).strip()
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        system_sections = [
            "Bạn là Advanced Agent có bộ nhớ bền vững qua nhiều phiên.",
            "Trả lời bằng tiếng Việt, bám sát thông tin hiện còn hiệu lực trong <user_profile> và <compact_summary>.",
            "Khi người dùng đã đính chính thông tin (nơi ở, nghề nghiệp...), chỉ nêu thông tin hiện tại còn hiệu lực, "
            "không khẳng định lại thông tin cũ đã hết hiệu lực hoặc câu đùa/nơi đi họp.",
        ]
        if clean_profile:
            system_sections.append(f"<user_profile>\n{clean_profile}\n</user_profile>")
        if summary_text:
            system_sections.append(f"<compact_summary>\n{summary_text}\n</compact_summary>")

        system_content = "\n\n".join(system_sections)
        prompt_tokens = estimate_tokens(system_content) + sum(
            estimate_tokens(m.get("content", "")) for m in recent_messages
        )

        lc_messages = [SystemMessage(content=system_content)]
        for item in recent_messages:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        model = self.langchain_agent["model"]
        ai_msg = model.invoke(lc_messages)
        reply_text = message_text(ai_msg).strip() or "Đã cập nhật hồ sơ."

        provider_in = input_tokens_from_usage([ai_msg])
        if provider_in is not None:
            self.thread_provider_input_tokens[thread_id] = (
                self.thread_provider_input_tokens.get(thread_id, 0) + provider_in
            )

        self.compact_memory.append(thread_id, "assistant", reply_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_in,
            "agent_tokens": turn_tokens,
            "mode": "live",
        }
