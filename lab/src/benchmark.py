from __future__ import annotations

import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config

_TABLE_HEADERS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

_UNCERTAIN_PHRASES = (
    "không biết",
    "chưa có thông tin",
    "không nhớ",
    "chưa biết",
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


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
    """Read UTF-8 JSON benchmark conversations from disk."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings match, 0.5 if partial, 0.0 if none or empty."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline lexical + structural quality heuristic in [0.0, 5.0].

    Formula:
      - Empty answer -> 0.0
      - Fact coverage (0.0 - 3.0): 3.0 * (matched_expected / len(expected)) if expected else 0.0
      - Substance & conciseness (0.0 - 1.0): +0.5 if len >= 15 chars, +0.5 if len <= 400 chars
      - Honesty / directness (0.0 - 1.0): +1.0 if matched > 0 and no inability phrase;
        +0.5 if matched == 0 and answer honestly states missing info; 0.0 otherwise.
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = _norm(cleaned)
    hits = sum(1 for item in expected if _norm(item) in norm_answer) if expected else 0
    coverage = (hits / len(expected)) if expected else 0.0

    score = 3.0 * coverage
    if len(cleaned) >= 15:
        score += 0.5
    if len(cleaned) <= 400:
        score += 0.5

    admits_missing = any(phrase in norm_answer for phrase in _UNCERTAIN_PHRASES)
    if hits > 0 and not admits_missing:
        score += 1.0
    elif hits == 0 and admits_missing:
        score += 0.5

    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations using the unified benchmark protocol.

    - Feeds each conversation's turns into its own training thread.
    - Immediately asks every recall question for that conversation in its own fresh thread.
    - Aggregates tokens, prompt tokens, and compactions across ALL training + recall threads.
    - Computes memory growth across all unique users in the suite.
    """

    _ = config
    user_ids: list[str] = []
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in user_ids:
            user_ids.append(uid)

    initial_memory = {uid: int(agent.memory_file_size(uid)) for uid in user_ids}
    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}-train-{conv_idx}"
        all_threads.append(train_thread)

        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(tid)) for tid in all_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(tid)) for tid in all_threads)
    compactions = sum(int(agent.compaction_count(tid)) for tid in all_threads)
    memory_growth_bytes = sum(int(agent.memory_file_size(uid)) - initial_memory[uid] for uid in user_ids)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into a GitHub-flavored Markdown table."""

    table_data = [
        [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        for row in rows
    ]

    try:
        from tabulate import tabulate

        return tabulate(table_data, headers=_TABLE_HEADERS, tablefmt="github")
    except ImportError:
        widths = [
            max(len(_TABLE_HEADERS[col]), *(len(r[col]) for r in table_data)) if table_data else len(_TABLE_HEADERS[col])
            for col in range(len(_TABLE_HEADERS))
        ]
        header_line = "| " + " | ".join(_TABLE_HEADERS[i].ljust(widths[i]) for i in range(len(_TABLE_HEADERS))) + " |"
        sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(_TABLE_HEADERS))) + " |"
        body_lines = [
            "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(_TABLE_HEADERS))) + " |"
            for r in table_data
        ]
        return "\n".join([header_line, sep_line, *body_lines])


def _run_suite(title: str, dataset_path: Path, base_config) -> list[BenchmarkRow]:
    conversations = load_conversations(dataset_path)
    total_turns = sum(len(c["turns"]) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmpdir:
        suite_config = dataclasses.replace(base_config, state_dir=Path(tmpdir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]

    print(f"=== {title} ({len(conversations)} conversations, {total_turns} turns, {total_recalls} recall questions) ===")
    print(format_rows(rows))
    print()
    return rows


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites offline with clean isolated state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    _run_suite("Standard Benchmark", config.data_dir / "conversations.json", config)
    _run_suite("Long-Context Stress Benchmark", config.data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()
