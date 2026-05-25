"""
DeepEval evaluation runner for ProShield Commercial Insurance AI Copilot.
Run: python evaluation/run_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from deepeval import evaluate
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

API_URL = "http://localhost:8000"
TEST_DATASET_PATH = "evaluation/test_dataset.json"


def load_dataset():
    with open(TEST_DATASET_PATH) as f:
        return json.load(f)


def run_evaluation():
    dataset = load_dataset()

    faithfulness_metric = FaithfulnessMetric(threshold=0.88, verbose_mode=True)
    relevancy_metric    = AnswerRelevancyMetric(threshold=0.80, verbose_mode=True)

    test_cases = []
    results_log = []

    print(f"Running evaluation on {len(dataset)} test cases...\n")

    for item in dataset:
        # Skip guardrail tests from metric scoring (they test blocking, not quality)
        if item.get("is_guardrail_test"):
            print(f"[SKIP — guardrail test] {item['id']}: {item['question'][:60]}...")
            continue

        print(f"[{item['id']}] {item['question'][:70]}...")

        try:
            resp = httpx.post(
                f"{API_URL}/chat",
                json={
                    "query": item["question"],
                    "session_id": f"eval-{item['id']}",
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()

            actual_output = data["answer"]
            sources = data.get("sources", [])
            confidence = data.get("confidence", "?")
            reflections = data.get("reflections_used", 0)
            web_used = data.get("used_web_search", False)

            print(f"  → Confidence: {confidence}, Reflections: {reflections}, Web: {web_used}")

            retrieval_context = [
                f"{s.get('file', '?')} — {s.get('section', '?')}, p.{s.get('page', '?')}"
                for s in sources
            ]

            case = LLMTestCase(
                input=item["question"],
                actual_output=actual_output,
                expected_output=item.get("expected_answer", ""),
                retrieval_context=retrieval_context if retrieval_context else None,
            )
            test_cases.append(case)
            results_log.append({
                "id": item["id"],
                "category": item.get("category"),
                "confidence": confidence,
                "reflections": reflections,
                "web_used": web_used,
                "sources_count": len(sources),
            })

        except Exception as e:
            print(f"  ERROR: {e}")

    if not test_cases:
        print("\nNo test cases to evaluate.")
        return

    print(f"\nRunning DeepEval metrics on {len(test_cases)} cases...\n")
    results = evaluate(test_cases, [faithfulness_metric, relevancy_metric])

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total test cases evaluated: {len(test_cases)}")

    # Compute per-metric averages
    faith_scores = [
        tc.metrics_metadata["FaithfulnessMetric"].score
        for tc in test_cases
        if hasattr(tc, "metrics_metadata") and "FaithfulnessMetric" in (tc.metrics_metadata or {})
    ]
    rel_scores = [
        tc.metrics_metadata["AnswerRelevancyMetric"].score
        for tc in test_cases
        if hasattr(tc, "metrics_metadata") and "AnswerRelevancyMetric" in (tc.metrics_metadata or {})
    ]

    if faith_scores:
        avg_faith = sum(faith_scores) / len(faith_scores)
        print(f"Faithfulness Score:     {avg_faith:.3f}  (threshold: 0.88)")
        print(f"  → {'✅ PASS' if avg_faith >= 0.88 else '❌ FAIL'}")

    if rel_scores:
        avg_rel = sum(rel_scores) / len(rel_scores)
        print(f"Answer Relevancy Score: {avg_rel:.3f}  (threshold: 0.80)")
        print(f"  → {'✅ PASS' if avg_rel >= 0.80 else '❌ FAIL'}")

    # Reflection stats
    reflection_cases = [r for r in results_log if r["reflections"] > 0]
    web_cases        = [r for r in results_log if r["web_used"]]
    print(f"\nReflection loop triggered: {len(reflection_cases)}/{len(results_log)} cases")
    print(f"Web search fallback used:  {len(web_cases)}/{len(results_log)} cases")

    print("\nEvaluation complete.")
    return results


if __name__ == "__main__":
    run_evaluation()
