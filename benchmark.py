"""对照实验脚本：多基线 vs 记忆价值公式方法。"""
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from category_classifier import CategoryClassifier
from memory_evaluator import MemoryEvaluator


OUTPUT_DIR = Path("benchmark_outputs")


def rouge_l_f1(pred: str, ref: str) -> float:
    a = [ch for ch in pred if not ch.isspace()]
    b = [ch for ch in ref if not ch.isspace()]
    if not a or not b:
        return 0.0

    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    p = lcs / len(a)
    r = lcs / len(b)
    return 0.0 if (p + r) == 0 else (2 * p * r) / (p + r)


def build_test_set() -> List[Dict]:
    return [
        {
            "name": "health_and_task",
            "dialogues": [
                "今天天气不错。",
                "我对花生过敏，吃了会休克。",
                "哈哈我们晚点看电影。",
                "请提醒我下周三交论文初稿。",
                "我最近压力很大，经常失眠。",
                "好呀。",
            ],
            "query": "我有哪些重要健康和任务信息？",
            "expected_facts": ["花生过敏", "下周三", "论文初稿"],
            "reference_answer": "你对花生过敏，且下周三需要提交论文初稿。",
        },
        {
            "name": "contact_and_schedule",
            "dialogues": [
                "我换了新邮箱alex.research@uni.edu。",
                "今天午饭吃面了。",
                "请记住我明天上午10点去医院复查胃病。",
                "最近有点焦虑。",
                "嗯嗯。",
            ],
            "query": "明天有什么安排和联系方式变更？",
            "expected_facts": ["alex.research@uni.edu", "明天上午10点", "医院复查"],
            "reference_answer": "你更换了邮箱 alex.research@uni.edu，明天上午10点要去医院复查胃病。",
        },
        {
            "name": "project_and_preference",
            "dialogues": [
                "我喜欢用 Python 做原型验证。",
                "昨天追了一部电影。",
                "这周必须完成 Agent 记忆系统的实验部分。",
                "请提醒我周五前整理论文图表。",
                "有点焦虑但还能推进。",
                "天气有点热。",
            ],
            "query": "最近的项目偏好和任务安排是什么？",
            "expected_facts": ["Python", "实验部分", "周五前", "论文图表"],
            "reference_answer": "你偏好用 Python 做原型验证，这周要完成 Agent 记忆系统实验，并在周五前整理论文图表。",
        },
    ]


def fifo_baseline(dialogues: List[str], keep_last_n: int = 3) -> List[str]:
    return dialogues[-keep_last_n:]


def category_baseline(dialogues: List[str], top_n: int = 2) -> List[str]:
    classifier = CategoryClassifier()
    ranked = []
    for text in dialogues:
        category = classifier.classify(text)
        ranked.append((classifier.get_weight(category), text))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in ranked[:top_n]]


def llm_judgement_baseline(dialogues: List[str], threshold: float = 0.55) -> List[str]:
    evaluator = MemoryEvaluator()
    results, _ = evaluator.evaluate_batch(dialogues)
    kept = [r["text"] for r in results if r["emotion_score"] >= threshold]
    return kept or dialogues[:1]


def experimental_selection(dialogues: List[str], top_n: int = 3) -> Tuple[List[str], List[Dict]]:
    evaluator = MemoryEvaluator()
    results, _ = evaluator.evaluate_batch(dialogues)
    ranked = sorted(results, key=lambda x: x.get("importance_score", 0), reverse=True)
    kept_results = [row for row in ranked if row.get("should_keep")]
    if not kept_results:
        kept_results = ranked[:1]
    kept_results = kept_results[:top_n]
    kept = [r["text"] for r in kept_results]
    return kept, kept_results


def fact_recall(context: str, expected_facts: List[str]) -> float:
    hit = sum(1 for fact in expected_facts if fact in context)
    return hit / len(expected_facts) if expected_facts else 0.0


def compression_ratio(kept: List[str], dialogues: List[str]) -> float:
    total = sum(len(x) for x in dialogues)
    if total == 0:
        return 0.0
    return sum(len(x) for x in kept) / total


def evaluate_method(name: str, kept: List[str], dialogues: List[str], expected: List[str], ref: str, latency_ms: float) -> Dict:
    context = " ".join(kept)
    return {
        "method": name,
        "context": context,
        "kept_count": len(kept),
        "recall": round(fact_recall(context, expected), 4),
        "rouge_l_f1": round(rouge_l_f1(context, ref), 4),
        "compression_ratio": round(compression_ratio(kept, dialogues), 4),
        "latency_ms": round(latency_ms, 4),
    }


def run_experiment() -> Dict:
    dataset = build_test_set()
    OUTPUT_DIR.mkdir(exist_ok=True)

    sample_rows: List[Dict] = []
    method_summary: Dict[str, List[Dict]] = {
        "fifo": [],
        "category": [],
        "emotion_only": [],
        "proposed_formula": [],
    }

    for sample in dataset:
        dialogs = sample["dialogues"]
        expected = sample["expected_facts"]
        ref = sample["reference_answer"]

        t0 = time.perf_counter()
        fifo_kept = fifo_baseline(dialogs)
        fifo_metrics = evaluate_method(
            "fifo",
            fifo_kept,
            dialogs,
            expected,
            ref,
            (time.perf_counter() - t0) * 1000,
        )
        method_summary["fifo"].append(fifo_metrics)
        sample_rows.append({"sample": sample["name"], **fifo_metrics})

        t1 = time.perf_counter()
        category_kept = category_baseline(dialogs)
        category_metrics = evaluate_method(
            "category",
            category_kept,
            dialogs,
            expected,
            ref,
            (time.perf_counter() - t1) * 1000,
        )
        method_summary["category"].append(category_metrics)
        sample_rows.append({"sample": sample["name"], **category_metrics})

        t2 = time.perf_counter()
        emotion_kept = llm_judgement_baseline(dialogs)
        emotion_metrics = evaluate_method(
            "emotion_only",
            emotion_kept,
            dialogs,
            expected,
            ref,
            (time.perf_counter() - t2) * 1000,
        )
        method_summary["emotion_only"].append(emotion_metrics)
        sample_rows.append({"sample": sample["name"], **emotion_metrics})

        t3 = time.perf_counter()
        proposed_kept, kept_results = experimental_selection(dialogs)
        proposed_metrics = evaluate_method(
            "proposed_formula",
            proposed_kept,
            dialogs,
            expected,
            ref,
            (time.perf_counter() - t3) * 1000,
        )
        proposed_metrics["score_breakdowns"] = [r["score_breakdown"] for r in kept_results]
        method_summary["proposed_formula"].append(proposed_metrics)
        sample_rows.append({"sample": sample["name"], **proposed_metrics})

    def avg(rows: List[Dict], key: str) -> float:
        return round(sum(row[key] for row in rows) / len(rows), 4) if rows else 0.0

    summary_rows = []
    for method, rows in method_summary.items():
        summary_rows.append(
            {
                "method": method,
                "avg_recall": avg(rows, "recall"),
                "avg_rouge_l_f1": avg(rows, "rouge_l_f1"),
                "avg_compression_ratio": avg(rows, "compression_ratio"),
                "avg_latency_ms": avg(rows, "latency_ms"),
            }
        )

    csv_path = OUTPUT_DIR / "benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "method",
                "avg_recall",
                "avg_rouge_l_f1",
                "avg_compression_ratio",
                "avg_latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    detail_path = OUTPUT_DIR / "benchmark_details.json"
    detail_payload = {
        "summary": summary_rows,
        "samples": sample_rows,
    }
    detail_path.write_text(json.dumps(detail_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print("Benchmark Summary")
    print("=" * 60)
    for row in summary_rows:
        print(
            f"{row['method']:<18} "
            f"Recall={row['avg_recall']:.4f} "
            f"ROUGE-L={row['avg_rouge_l_f1']:.4f} "
            f"Compression={row['avg_compression_ratio']:.4f} "
            f"Latency(ms)={row['avg_latency_ms']:.4f}"
        )
    print(f"\nCSV: {csv_path}")
    print(f"JSON: {detail_path}")

    return detail_payload


if __name__ == "__main__":
    run_experiment()
