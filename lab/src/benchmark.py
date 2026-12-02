from __future__ import annotations

import argparse
import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load UTF-8 JSON benchmark conversations from disk."""

    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Compute normalized recall score (1.0 = all matched, 0.5 = partial, 0.0 = none or empty expected)."""

    if not expected:
        return 0.0
    norm_answer = unicodedata.normalize("NFC", answer or "").casefold()
    norm_expected = [unicodedata.normalize("NFC", str(item)).casefold() for item in expected]

    matched = sum(1 for item in norm_expected if item and item in norm_answer)
    if matched == len(norm_expected):
        return 1.0
    if matched > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score offline response quality on [0.0, 5.0] from recall coverage, informativeness, and conciseness.

    Formula:
    - S_recall (0..3.0): 3.0 * (matched_expected / len(expected)), or 1.5 if expected is empty.
    - S_info   (0..1.0): 0.2 if abstaining with zero recall, 1.0 if length >= 6 chars, else 0.5.
    - S_concise(0..1.0): 1.0 if 2 <= est_tokens <= 120, 0.6 if <= 250, else 0.2.
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    folded = cleaned.casefold()
    if expected:
        norm_expected = [unicodedata.normalize("NFC", str(x)).casefold() for x in expected]
        matched = sum(1 for x in norm_expected if x and x in folded)
        s_recall = 3.0 * (matched / len(norm_expected))
    else:
        matched = 0
        s_recall = 1.5

    abstains = any(
        phrase in folded
        for phrase in ("chưa có thông tin", "không biết", "chưa biết", "không có thông tin")
    )
    if abstains and matched == 0:
        s_info = 0.2
    elif len(cleaned) >= 6:
        s_info = 1.0
    else:
        s_info = 0.5

    tok = estimate_tokens(cleaned)
    if 2 <= tok <= 120:
        s_concise = 1.0
    elif 120 < tok <= 250:
        s_concise = 0.6
    else:
        s_concise = 0.2

    total = min(5.0, max(0.0, s_recall + s_info + s_concise))
    return round(total, 2)


def run_agent_benchmark(
    agent_name: str,
    agent: Any,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate an agent across conversations using isolated fresh threads per recall question."""

    del config  # Agent already holds its isolated suite config.

    unique_users: list[str] = []
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in unique_users:
            unique_users.append(uid)

    initial_sizes = {uid: int(agent.memory_file_size(uid)) for uid in unique_users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        user_id = str(conv["user_id"])

        train_thread = f"train-{conv_idx}-{conv_id}"
        used_threads.append(train_thread)
        for turn_text in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn_text))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall-{conv_idx}-{conv_id}-{q_idx}"
            used_threads.append(recall_thread)
            question_text = str(item["question"])
            expected_list = list(item.get("expected_contains", []))

            result = agent.reply(user_id, recall_thread, question_text)
            answer_text = str(result.get("response", ""))

            recall_scores.append(recall_points(answer_text, expected_list))
            quality_scores.append(heuristic_quality(answer_text, expected_list))

    total_agent_tokens = sum(int(agent.token_usage(tid)) for tid in used_threads)
    total_prompt_tokens = sum(int(agent.prompt_token_usage(tid)) for tid in used_threads)
    total_compactions = sum(int(agent.compaction_count(tid)) for tid in used_threads)
    memory_growth = sum(
        max(0, int(agent.memory_file_size(uid)) - initial_sizes[uid]) for uid in unique_users
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub Markdown table with required column labels."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(
    suite_title: str,
    conversations: list[dict[str, Any]],
    base_config: LabConfig,
    *,
    force_offline: bool = True,
) -> tuple[list[BenchmarkRow], dict[str, int]]:
    """Run Baseline and Advanced agents on a suite in isolated temporary directories."""

    provider_usage: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as tmp_base, tempfile.TemporaryDirectory() as tmp_adv:
        cfg_base = replace(base_config, state_dir=Path(tmp_base))
        cfg_adv = replace(base_config, state_dir=Path(tmp_adv))

        baseline = BaselineAgent(cfg_base, force_offline=force_offline)
        advanced = AdvancedAgent(cfg_adv, force_offline=force_offline)

        row_base = run_agent_benchmark("Baseline", baseline, conversations, cfg_base)
        row_adv = run_agent_benchmark("Advanced", advanced, conversations, cfg_adv)

        if not force_offline:
            provider_usage["Baseline"] = sum(
                baseline.provider_prompt_token_usage(tid) for tid in baseline.sessions
            )
            provider_usage["Advanced"] = sum(
                advanced.provider_prompt_token_usage(tid)
                for tid in advanced.thread_provider_input_tokens
            )

    print(f"=== {suite_title} ===")
    print(format_rows([row_base, row_adv]))
    if not force_offline and provider_usage:
        print(
            f"Provider reported input_tokens ({base_config.model.provider}/{base_config.model.model_name}): "
            f"Baseline={provider_usage['Baseline']}, Advanced={provider_usage['Advanced']}"
        )
    print()
    return [row_base, row_adv], provider_usage


def main(argv: list[str] | None = None) -> None:
    """Run Standard and Long-Context Stress benchmarks (offline by default; `--live` for B3)."""

    parser = argparse.ArgumentParser(description="Run Day18 Track3 Memory Systems Benchmark.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run benchmark against configured live LLM provider instead of offline deterministic mode.",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "standard", "stress"),
        default="all",
        help="Select which benchmark suite to execute.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    force_offline = not args.live

    if args.live and not config.live_mode:
        raise SystemExit(
            "Live mode requested (--live), but LLM_PROVIDER or provider credentials are not active."
        )

    standard_convs = load_conversations(config.data_dir / "conversations.json")
    stress_convs = load_conversations(config.data_dir / "advanced_long_context.json")

    mode_banner = (
        f"LIVE ({config.model.provider}: {config.model.model_name})"
        if args.live
        else "OFFLINE (deterministic)"
    )
    print(f"Benchmark Mode: {mode_banner}\n")

    if args.suite in ("all", "standard"):
        _run_suite(
            "Standard Benchmark (10 conversations, 101 turns, 14 recall questions)",
            standard_convs,
            config,
            force_offline=force_offline,
        )
    if args.suite in ("all", "stress"):
        _run_suite(
            "Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)",
            stress_convs,
            config,
            force_offline=force_offline,
        )


if __name__ == "__main__":
    main()
