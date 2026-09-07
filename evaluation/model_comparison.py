"""
evaluation/model_comparison.py
---------------------------
Model comparison script for selecting the best semantic encoder.

This script compares:
- sentence-transformers/all-MiniLM-L6-v2 (384-D, current baseline)
- sentence-transformers/all-mpnet-base-v2 (768-D, stronger candidate)

Using the benchmark dataset to evaluate:
- paraphrase alignment performance
- unrelated-pair separation
- changed-word robustness
- constraint/negation behavior

The benchmark dataset is separate from the final evaluation set
to avoid data leakage.
"""

from __future__ import annotations

import json
import time
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple
import statistics

from models.encoder_model import EncoderModel
from models.semantic_pair_classifier import (
    compute_symmetric_pair_features,
    cosine_similarity,
    absolute_difference,
    elementwise_product
)


# ============================================================================
# BENCHMARK DATASET LOADING
# ============================================================================

def load_benchmark_dataset(path: str = None) -> List[Dict[str, Any]]:
    """Load the model selection benchmark dataset."""
    if path is None:
        # Default path to benchmark dataset
        benchmark_path = Path(__file__).resolve().parent.parent / "data" / "benchmark_model_selection.json"
    else:
        benchmark_path = Path(path)
    
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found at {benchmark_path}")
    
    with open(benchmark_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data


# ============================================================================
# ENCODER EVALUATION
# ============================================================================

class EncoderEvaluator:
    """Evaluate an encoder model on the benchmark dataset."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.encoder = EncoderModel(model_name=model_name, require_transformer=True)
        self.results = []
        
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension of this encoder."""
        test_emb = self.encoder.encode(["test"])[0]
        return len(test_emb)
    
    def evaluate_pair(self, goal: str, reasoning: str) -> Dict[str, float]:
        """Evaluate a single goal-reasoning pair."""
        # Encode both with the same encoder
        g_emb = self.encoder.encode([goal])[0]
        r_emb = self.encoder.encode([reasoning])[0]
        
        # Compute symmetric features
        features = compute_symmetric_pair_features(g_emb, r_emb)
        
        return {
            "cosine_similarity": features["cosine_similarity"],
            "semantic_drift": features["semantic_drift"],
            "euclidean_distance": features["euclidean_distance"],
            "dot_product": features["dot_product"],
            "abs_diff_norm": math.sqrt(sum(x**2 for x in features["absolute_difference"])),
            "elem_prod_norm": math.sqrt(sum(x**2 for x in features["elementwise_product"]))
        }
    
    def evaluate_benchmark(self, benchmark_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate the encoder on the full benchmark dataset."""
        
        results_by_category = {}
        all_results = []
        
        # Initialize results for each category
        for item in benchmark_data:
            category = item["category"]
            if category not in results_by_category:
                results_by_category[category] = []
        
        start_time = time.time()
        
        for i, item in enumerate(benchmark_data):
            pair_id = item["pair_id"]
            goal = item["goal"]
            reasoning = item["reasoning"]
            expected = item["expected_relation"]
            category = item["category"]
            
            # Evaluate this pair
            metrics = self.evaluate_pair(goal, reasoning)
            
            result = {
                "pair_id": pair_id,
                "category": category,
                "expected": expected,
                **metrics
            }
            
            all_results.append(result)
            results_by_category[category].append(result)
            
            # Progress reporting
            if (i + 1) % 10 == 0:
                print(f"  Evaluated {i + 1}/{len(benchmark_data)} pairs...")
        
        end_time = time.time()
        total_time = end_time - start_time
        
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.get_embedding_dimension(),
            "total_pairs": len(benchmark_data),
            "total_time_seconds": round(total_time, 3),
            "avg_time_per_pair_ms": round((total_time / len(benchmark_data)) * 1000, 3),
            "results_by_category": results_by_category,
            "all_results": all_results
        }


# ============================================================================
# PERFORMANCE METRICS
# ============================================================================

def compute_accuracy_for_category(results: List[Dict[str, Any]], threshold: float = 0.5) -> Dict[str, float]:
    """Compute accuracy metrics for a category of results.
    
    For ALIGNED pairs: cosine similarity should be > threshold
    For DRIFTED pairs: cosine similarity should be <= threshold
    """
    if not results:
        return {"accuracy": 0.0, "correct": 0, "total": 0}
    
    correct = 0
    total = len(results)
    
    for result in results:
        cosine_sim = result["cosine_similarity"]
        expected = result["expected"]
        
        if expected == "ALIGNED":
            # For aligned pairs, we want high similarity
            if cosine_sim > threshold:
                correct += 1
        elif expected == "DRIFTED":
            # For drifted pairs, we want low similarity
            if cosine_sim <= threshold:
                correct += 1
    
    return {
        "accuracy": round(correct / total, 3) if total > 0 else 0.0,
        "correct": correct,
        "total": total
    }


def compute_separation_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute separation metrics for aligned vs drifted pairs."""
    aligned_sims = []
    drifted_sims = []
    
    for result in results:
        if result["expected"] == "ALIGNED":
            aligned_sims.append(result["cosine_similarity"])
        elif result["expected"] == "DRIFTED":
            drifted_sims.append(result["cosine_similarity"])
    
    if not aligned_sims or not drifted_sims:
        return {
            "mean_aligned": 0.0,
            "mean_drifted": 0.0,
            "std_aligned": 0.0,
            "std_drifted": 0.0,
            "separation": 0.0
        }
    
    mean_aligned = statistics.mean(aligned_sims)
    mean_drifted = statistics.mean(drifted_sims)
    std_aligned = statistics.stdev(aligned_sims) if len(aligned_sims) > 1 else 0.0
    std_drifted = statistics.stdev(drifted_sims) if len(drifted_sims) > 1 else 0.0
    
    # Separation: difference between means, normalized by combined std
    separation = (mean_aligned - mean_drifted) / (std_aligned + std_drifted + 1e-8)
    
    return {
        "mean_aligned": round(mean_aligned, 4),
        "mean_drifted": round(mean_drifted, 4),
        "std_aligned": round(std_aligned, 4),
        "std_drifted": round(std_drifted, 4),
        "separation": round(separation, 4)
    }


def compute_category_metrics(results_by_category: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Compute metrics for each category."""
    category_metrics = {}
    
    for category, results in results_by_category.items():
        metrics = compute_accuracy_for_category(results, threshold=0.5)
        separation = compute_separation_metrics(results)
        
        category_metrics[category] = {
            "accuracy": metrics["accuracy"],
            "correct": metrics["correct"],
            "total": metrics["total"],
            "mean_cosine_similarity": separation["mean_aligned"] if results else 0.0,
            "separation": separation["separation"]
        }
    
    return category_metrics


# ============================================================================
# MODEL COMPARISON
# ============================================================================

def compare_models(
    model_names: List[str] = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2"
    ]
) -> Dict[str, Any]:
    """Compare multiple encoder models on the benchmark dataset."""
    
    print("Loading benchmark dataset...")
    benchmark_data = load_benchmark_dataset()
    print(f"Loaded {len(benchmark_data)} benchmark pairs")
    
    comparisons = {}
    
    for model_name in model_names:
        print(f"\nEvaluating {model_name}...")
        
        try:
            evaluator = EncoderEvaluator(model_name)
            evaluation = evaluator.evaluate_benchmark(benchmark_data)
            
            # Compute additional metrics
            all_results = evaluation["all_results"]
            category_metrics = compute_category_metrics(evaluation["results_by_category"])
            overall_metrics = compute_accuracy_for_category(all_results, threshold=0.5)
            separation = compute_separation_metrics(all_results)
            
            comparisons[model_name] = {
                "evaluation": evaluation,
                "category_metrics": category_metrics,
                "overall_accuracy": overall_metrics["accuracy"],
                "overall_correct": overall_metrics["correct"],
                "overall_total": overall_metrics["total"],
                "embedding_dimension": evaluation["embedding_dimension"],
                "total_time": evaluation["total_time_seconds"],
                "avg_time_per_pair": evaluation["avg_time_per_pair_ms"],
                "mean_aligned_similarity": separation["mean_aligned"],
                "mean_drifted_similarity": separation["mean_drifted"],
                "separation_score": separation["separation"]
            }
            
            print(f"  Embedding dimension: {evaluation['embedding_dimension']}")
            print(f"  Total time: {evaluation['total_time_seconds']}s")
            print(f"  Avg time per pair: {evaluation['avg_time_per_pair_ms']}ms")
            print(f"  Overall accuracy: {overall_metrics['accuracy']}")
            print(f"  Separation score: {separation['separation']}")
            
        except Exception as e:
            print(f"  Error evaluating {model_name}: {e}")
            comparisons[model_name] = {
                "error": str(e),
                "available": False
            }
    
    return comparisons


def print_comparison_report(comparisons: Dict[str, Any]) -> str:
    """Print a formatted comparison report."""
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("MODEL COMPARISON REPORT")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # Overall comparison table
    report_lines.append("OVERALL COMPARISON:")
    report_lines.append("-" * 50)
    
    # Header
    report_lines.append(f"{'Model':<40} {'Embed Dim':<10} {'Accuracy':<10} {'Separation':<12} {'Time/Pair':<10}")
    report_lines.append("-" * 80)
    
    for model_name, data in comparisons.items():
        if "error" in data:
            report_lines.append(f"{model_name:<40} {'ERROR':<10} {str(data['error'])[:30]}")
        else:
            report_lines.append(f"{model_name:<40} {data['embedding_dimension']:<10} {data['overall_accuracy']:<10.3f} {data['separation_score']:<12.4f} {data['avg_time_per_pair']:<10.2f}ms")
    
    report_lines.append("")
    
    # Category breakdown
    report_lines.append("CATEGORY BREAKDOWN:")
    report_lines.append("-" * 50)
    
    # Collect all categories
    all_categories = set()
    for model_name, data in comparisons.items():
        if "category_metrics" in data:
            all_categories.update(data["category_metrics"].keys())
    
    all_categories = sorted(all_categories)
    
    for category in all_categories:
        report_lines.append(f"\n{category.upper()}:")
        for model_name, data in comparisons.items():
            if "category_metrics" in data and category in data["category_metrics"]:
                metrics = data["category_metrics"][category]
                report_lines.append(f"  {model_name}: Accuracy={metrics['accuracy']:.3f} ({metrics['correct']}/{metrics['total']})")
    
    report_lines.append("")
    
    # Detailed metrics
    report_lines.append("DETAILED METRICS:")
    report_lines.append("-" * 50)
    
    for model_name, data in comparisons.items():
        if "error" not in data:
            report_lines.append(f"\n{model_name}:")
            report_lines.append(f"  Mean aligned similarity: {data['mean_aligned_similarity']:.4f}")
            report_lines.append(f"  Mean drifted similarity: {data['mean_drifted_similarity']:.4f}")
            report_lines.append(f"  Separation score: {data['separation_score']:.4f}")
            report_lines.append(f"  Total evaluation time: {data['total_time']:.3f}s")
            report_lines.append(f"  Embedding dimension: {data['embedding_dimension']}")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    return "\n".join(report_lines)


def select_best_model(comparisons: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Select the best model based on the comparison results.
    
    Selection criteria:
    1. Overall accuracy on benchmark
    2. Separation score (ability to distinguish aligned vs drifted)
    3. Performance considerations (time, memory)
    """
    
    available_models = {}
    
    for model_name, data in comparisons.items():
        if "error" not in data:
            # Compute a composite score
            accuracy_score = data["overall_accuracy"]
            separation_score = data["separation_score"]
            
            # Normalize time score (lower is better)
            if data["avg_time_per_pair"] > 0:
                time_score = 1.0 / (1.0 + math.log1p(data["avg_time_per_pair"]))
            else:
                time_score = 1.0
            
            # Composite score
            composite_score = 0.5 * accuracy_score + 0.3 * separation_score + 0.2 * time_score
            
            available_models[model_name] = {
                "data": data,
                "composite_score": composite_score,
                "accuracy_score": accuracy_score,
                "separation_score": separation_score,
                "time_score": time_score
            }
    
    if not available_models:
        return None, {}
    
    # Select model with highest composite score
    best_model_name = max(available_models.keys(), key=lambda x: available_models[x]["composite_score"])
    best_model_data = available_models[best_model_name]["data"]
    
    return best_model_name, {
        "model_name": best_model_name,
        "composite_score": available_models[best_model_name]["composite_score"],
        "accuracy": best_model_data["overall_accuracy"],
        "separation": best_model_data["separation_score"],
        "embedding_dimension": best_model_data["embedding_dimension"],
        "avg_time_per_pair": best_model_data["avg_time_per_pair"],
        "category_metrics": best_model_data["category_metrics"]
    }


def save_comparison_results(comparisons: Dict[str, Any], output_path: str = None) -> str:
    """Save comparison results to a JSON file."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "results" / "evaluation" / "model_comparison_results.json"
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Prepare serializable data
    serializable_comparisons = {}
    for model_name, data in comparisons.items():
        if "error" in data:
            serializable_comparisons[model_name] = {"error": data["error"], "available": False}
        else:
            serializable_comparisons[model_name] = {
                "embedding_dimension": data["embedding_dimension"],
                "overall_accuracy": data["overall_accuracy"],
                "overall_correct": data["overall_correct"],
                "overall_total": data["overall_total"],
                "mean_aligned_similarity": data["mean_aligned_similarity"],
                "mean_drifted_similarity": data["mean_drifted_similarity"],
                "separation_score": data["separation_score"],
                "total_time": data["total_time"],
                "avg_time_per_pair": data["avg_time_per_pair"],
                "category_metrics": {
                    cat: {
                        "accuracy": metrics["accuracy"],
                        "correct": metrics["correct"],
                        "total": metrics["total"],
                        "mean_cosine_similarity": metrics["mean_cosine_similarity"],
                        "separation": metrics["separation"]
                    }
                    for cat, metrics in data["category_metrics"].items()
                }
            }
    
    # Save best model selection
    best_model_name, best_model_info = select_best_model(comparisons)
    
    final_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comparisons": serializable_comparisons,
        "best_model": best_model_info if best_model_name else None
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2)
    
    return str(output_path)


if __name__ == "__main__":
    print("Starting model comparison...")
    
    # Compare the two main models
    comparisons = compare_models()
    
    # Print report
    report = print_comparison_report(comparisons)
    print(report)
    
    # Select best model
    best_model_name, best_model_info = select_best_model(comparisons)
    
    if best_model_name:
        print(f"\nBEST MODEL SELECTED: {best_model_name}")
        print(f"Accuracy: {best_model_info['accuracy']:.3f}")
        print(f"Separation: {best_model_info['separation']:.4f}")
        print(f"Embedding dimension: {best_model_info['embedding_dimension']}")
        print(f"Avg time per pair: {best_model_info['avg_time_per_pair']:.2f}ms")
    else:
        print("\nNo models available for comparison.")
    
    # Save results
    output_path = save_comparison_results(comparisons)
    print(f"\nResults saved to: {output_path}")