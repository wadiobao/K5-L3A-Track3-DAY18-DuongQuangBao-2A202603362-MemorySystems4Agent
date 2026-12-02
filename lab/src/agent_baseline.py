from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text

_QUESTION_CHECK = re.compile(
    r"(?:\?\s*$|\b(?:là gì|tên gì|ở đâu|con gì|nghề gì|như thế nào|phải không|đúng không|hay không|"
    r"nhắc lại|tóm tắt|biết\s+\S+\s+là\s+ai|đâu\s+mới\s+là)\b|"
    r"\b(?:có|còn)\s+[^,.;!?]{1,35}\s+không\b)",
    re.IGNORECASE,
)


def _requested_profile_keys(question: str) -> list[str]:
    """Identify which profile attributes a user question is asking to recall."""

    q = normalize_text(question).casefold()
    keys: list[str] = []
    checks = (
        ("name", r"\b(?:tên|là\s+ai)\b"),
        ("location", r"\b(?:ở\s+đâu|nơi\s+ở|sống\s+ở|đang\s+sống|còn\s+ở|đang\s+ở)\b"),
        ("profession", r"\b(?:nghề|công\s+việc|làm\s+nghề)\b"),
        ("response_style", r"\b(?:style|kiểu\s+trả\s+lời|cách\s+trả\s+lời|trả\s+lời\s+mình\s+thích|trả\s+lời\s+như\s+thế\s+nào)\b"),
        ("interests", r"\b(?:mối\s+quan\s+tâm|quan\s+tâm|sở\s+thích\s+kỹ\s+thuật)\b"),
        ("favorite_drink", r"\b(?:đồ\s+uống|thức\s+uống|uống\s+gì)\b"),
        ("favorite_food", r"\b(?:món\s+ăn|món\s+yêu\s+thích|món\s+ruột|ăn\s+gì)\b"),
        ("pet", r"\b(?:nuôi\s+con\s+gì|nuôi\s+gì|thú\s+cưng|nuôi\s+bé\s+gì)\b"),
    )
    for key, pattern in checks:
        if re.search(pattern, q):
            keys.append(key)
    return keys


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    provider_input_tokens: int = 0


class BaselineAgent:
    """Agent A (Baseline): within-session thread memory only, without persistent `User.md` or compaction.

    Why: Serves as the experimental control demonstrating cross-session amnesia on fresh threads
    and O(N^2) cumulative prompt token growth on long threads.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route a turn through live mode (when configured) or deterministic offline mode."""

        del user_id  # Baseline strictly scopes memory by thread_id, never sharing across threads via user_id.
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative user + assistant estimated tokens for `thread_id`."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed across all turns in `thread_id`."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def provider_prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative input tokens reported by the live LLM provider for `thread_id`."""

        session = self.sessions.get(thread_id)
        return session.provider_input_tokens if session else 0

    def compaction_count(self, thread_id: str) -> int:
        del thread_id
        return 0

    def memory_file_size(self, user_id: str) -> int:
        del user_id
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic within-thread response without persistent storage."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        reply_text = self._build_thread_only_answer(session.messages, message)
        session.messages.append({"role": "assistant", "content": reply_text})

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        session.token_usage += turn_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "agent_tokens": turn_tokens,
            "mode": "offline",
        }

    def _build_thread_only_answer(self, messages: list[dict[str, str]], current_message: str) -> str:
        """Answer recall questions solely from facts stated earlier in the current thread."""

        if not _QUESTION_CHECK.search(normalize_text(current_message)):
            return "Đã ghi nhận thông tin trong phiên hiện tại."

        thread_facts: dict[str, str] = {}
        for msg in messages[:-1]:
            if msg.get("role") == "user":
                updates = extract_profile_updates(msg.get("content", ""))
                thread_facts.update(updates)

        if not thread_facts:
            return "Trong phiên hiện tại mình chưa có thông tin trước đó về bạn."

        requested = _requested_profile_keys(current_message)
        selected_keys = [k for k in requested if k in thread_facts]
        if not selected_keys and not requested:
            selected_keys = list(thread_facts.keys())

        if not selected_keys:
            return "Trong phiên hiện tại mình chưa có thông tin được hỏi."

        parts = [f"{PROFILE_FIELDS.get(k, k)}: {thread_facts[k]}" for k in selected_keys]
        return "Theo phiên hiện tại — " + "; ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        """Initialize a thread-scoped LangChain agent backed by `InMemorySaver` (Bonus B3)."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        system_prompt = (
            "Bạn là Baseline Agent chỉ nhớ lịch sử trong phiên hội thoại hiện tại. "
            "Trả lời ngắn gọn bằng tiếng Việt. Nếu phiên hiện tại chưa có thông tin người dùng hỏi, "
            "hãy nói rõ là chưa biết trong phiên này, tuyệt đối không tự đoán."
        )
        return create_agent(
            model=model,
            tools=[],
            system_prompt=system_prompt,
            checkpointer=InMemorySaver(),
        )

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Execute one live LLM turn using in-memory thread checkpointing."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        system_overhead = estimate_tokens(
            "Bạn là Baseline Agent chỉ nhớ lịch sử trong phiên hội thoại hiện tại."
        )
        prompt_tokens = system_overhead + sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        generated = turn_messages(result.get("messages", []))
        reply_text = message_text(generated[-1]).strip() if generated else ""
        if not reply_text:
            reply_text = "Đã ghi nhận."

        provider_in = input_tokens_from_usage(generated)
        if provider_in is not None:
            session.provider_input_tokens += provider_in

        session.messages.append({"role": "assistant", "content": reply_text})
        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        session.token_usage += turn_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_in,
            "agent_tokens": turn_tokens,
            "mode": "live",
        }
