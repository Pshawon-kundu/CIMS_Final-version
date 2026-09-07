"""
evaluation/comprehensive_evaluation.py
--------------------------------------
Comprehensive evaluation script for CIMS semantic encoder selection.

This script performs:
1. Model comparison benchmark (MiniLM vs MPNet) using cosine similarity thresholds
2. Training of classification heads with proper cross-validation
3. Ablation study: cosine-only vs learned classifier
4. Comprehensive performance reporting
5. Model selection with rationale

This is the main evaluation script for the encoder selection task.
"""

from __future__ import annotations

import json
import math
import time
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import defaultdict

# Ensure the CIMS package root is importable when run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.encoder_model import EncoderModel
from models.semantic_pair_classifier import (
    SemanticPairRiskClassifier,
    compute_symmetric_pair_features,
    create_pair_feature_vector,
    cosine_similarity
)
from evaluation.model_comparison import load_benchmark_dataset


def load_training_dataset() -> List[Dict[str, Any]]:
    """Load comprehensive training dataset from training module."""
    from training.train_semantic_classifier import create_training_dataset
    return create_training_dataset()


def split_by_family_stratified(data: List[Dict[str, Any]], test_ratio: float = 0.3) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split dataset by family with stratification to ensure balanced test set."""
    
    # Group by family
    families = defaultdict(list)
    for item in data:
        family_id = item["family_id"]
        families[family_id].append(item)
    
    # Sort families by ID for deterministic splitting
    family_ids = sorted(families.keys())
    
    # Calculate how many families we need for test set to get reasonable class balance
    total_families = len(family_ids)
    
    # Try different splits to find one with good class balance
    best_split = None
    best_balance = float('inf')
    
    # Try several different split points
    for test_count in range(max(1, int(total_families * 0.2)), min(total_families, int(total_families * 0.4) + 1)):
        test_families = family_ids[:test_count]
        train_families = family_ids[test_count:]
        
        test_data = []
        train_data = []
        
        for family_id in test_families:
            test_data.extend(families[family_id])
        for family_id in train_families:
            train_data.extend(families[family_id])
        
        # Calculate class balance (difference in proportions)
        train_labels = [item["label"] for item in train_data]
        test_labels = [item["label"] for item in test_data]
        
        if not test_labels or not train_labels:
            continue
            
        train_aligned_ratio = train_labels.count("ALIGNED") / len(train_labels) if train_labels else 0
        test_aligned_ratio = test_labels.count("ALIGNED") / len(test_labels) if test_labels else 0
        
        balance_diff = abs(train_aligned_ratio - test_aligned_ratio)
        
        if balance_diff < best_balance:
            best_balance = balance_diff
            best_split = (train_data, test_data)
    
    if best_split is None:
        # Fallback: simple split
        split_idx = int(len(family_ids) * test_ratio)
        test_families = family_ids[:split_idx]
        train_families = family_ids[split_idx:]
        
        test_data = []
        train_data = []
        for family_id in test_families:
            test_data.extend(families[family_id])
        for family_id in train_families:
            train_data.extend(families[family_id])
        
        return train_data, test_data
    
    return best_split


class ComprehensiveEvaluator:
    """Comprehensive evaluator for semantic models."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.encoder = EncoderModel(model_name=model_name, require_transformer=True)
        self.classifier = SemanticPairRiskClassifier(
            encoder=self.encoder,
            model_name=model_name
        )
        
        # Get embedding dimension
        self.embedding_dim = self.classifier.encoder.dimension
        self.feature_dim = self._get_feature_dimension()
        
    def _get_feature_dimension(self) -> int:
        """Calculate the feature dimension for this model."""
        # Feature vector includes: 4 scalars + embedding_dim (abs_diff) + embedding_dim (elem_product)
        return 4 + self.embedding_dim + self.embedding_dim
    
    def extract_features(self, goal: str, reasoning: str) -> Dict[str, Any]:
        """Extract semantic pair features."""
        return self.classifier.extract_pair_features(goal, reasoning)
    
    def evaluate_cosine_only(
        self, 
        data: List[Dict[str, Any]], 
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """Evaluate using cosine similarity threshold only."""
        predictions = []
        true_labels = []
        cosine_scores = []
        
        for item in data:
            features = self.extract_features(item["goal"], item["reasoning"])
            cosine_sim = features["cosine_similarity"]
            cosine_scores.append(cosine_sim)
            
            # Simple threshold-based classification
            if cosine_sim >= threshold:
                predicted_label = "ALIGNED"
            else:
                predicted_label = "DRIFTED"
                
            predictions.append(predicted_label)
            true_labels.append(item["label"])
        
        metrics = self._compute_metrics(true_labels, predictions)
        
        return {
            "method": "cosine_only",
            "threshold": threshold,
            "metrics": metrics,
            "cosine_scores": cosine_scores
        }
    
    def train_and_evaluate_classifier(
        self, 
        train_data: List[Dict[str, Any]], 
        test_data: List[Dict[str, Any]],
        head_type: str = "logistic_regression"
    ) -> Dict[str, Any]:
        """Train classification head and evaluate."""
        
        # Prepare training data for the classifier
        training_items = [
            {"goal": item["goal"], "reasoning": item["reasoning"], "label": item["label"]}
            for item in train_data
        ]
        
        # Train the classifier
        train_start = time.time()
        self.classifier.train_classifier(training_items, head_type=head_type)
        training_time = time.time() - train_start
        
        # Evaluate on test set
        test_metrics = self._evaluate_trained_classifier(test_data)
        
        # Evaluate on training set as well
        train_metrics = self._evaluate_trained_classifier(train_data)
        
        return {
            "method": f"trained_{head_type}",
            "training_time_seconds": round(training_time, 3),
            "feature_dimension": self.feature_dim,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "classifier_trained": True
        }
    
    def _evaluate_trained_classifier(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate a trained classifier on data."""
        predictions = []
        true_labels = []
        
        for item in data:
            result = self.classifier.classify_pair(item["goal"], item["reasoning"])
            predicted_label = result["semantic_model_risk"]
            
            predictions.append(predicted_label)
            true_labels.append(item["label"])
        
        return self._compute_metrics(true_labels, predictions)
    
    def _compute_metrics(self, true_labels: List[str], pred_labels: List[str]) -> Dict[str, Any]:
        """Compute comprehensive classification metrics."""
        
        classes = sorted(set(true_labels + pred_labels))
        
        # Basic accuracy
        correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == p)
        total = len(true_labels)
        accuracy = correct / total if total > 0 else 0.0
        
        # Per-class metrics
        precision_dict = {}
        recall_dict = {}
        f1_dict = {}
        support_dict = {}
        
        for cls in classes:
            true_positives = sum(1 for t, p in zip(true_labels, pred_labels) if t == cls and p == cls)
            false_positives = sum(1 for t, p in zip(true_labels, pred_labels) if t != cls and p == cls)
            false_negatives = sum(1 for t, p in zip(true_labels, pred_labels) if t == cls and p != cls)
            
            support = sum(1 for t in true_labels if t == cls)
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            precision_dict[cls] = round(precision, 4)
            recall_dict[cls] = round(recall, 4)
            f1_dict[cls] = round(f1, 4)
            support_dict[cls] = support
        
        # Macro averages
        macro_precision = statistics.mean(precision_dict.values()) if precision_dict else 0.0
        macro_recall = statistics.mean(recall_dict.values()) if recall_dict else 0.0
        macro_f1 = statistics.mean(f1_dict.values()) if f1_dict else 0.0
        
        # Confusion matrix
        confusion_matrix = {}
        for true_cls in classes:
            confusion_matrix[true_cls] = {}
            for pred_cls in classes:
                confusion_matrix[true_cls][pred_cls] = sum(
                    1 for t, p in zip(true_labels, pred_labels) if t == true_cls and p == pred_cls
                )
        
        return {
            "accuracy": round(accuracy, 4),
            "total": total,
            "correct": correct,
            "error_rate": round(1.0 - accuracy, 4),
            "precision_macro": round(macro_precision, 4),
            "recall_macro": round(macro_recall, 4),
            "f1_macro": round(macro_f1, 4),
            "per_class": {
                cls: {
                    "precision": precision_dict[cls],
                    "recall": recall_dict[cls],
                    "f1": f1_dict[cls],
                    "support": support_dict[cls]
                }
                for cls in classes
            },
            "confusion_matrix": confusion_matrix
        }
    
    def evaluate_benchmark_cosine(self, benchmark_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate on benchmark dataset using cosine similarity."""
        
        results_by_category = defaultdict(list)
        all_results = []
        
        start_time = time.time()
        
        for i, item in enumerate(benchmark_data):
            pair_id = item["pair_id"]
            goal = item["goal"]
            reasoning = item["reasoning"]
            expected = item["expected_relation"]
            category = item["category"]
            
            # Evaluate this pair
            features = self.extract_features(goal, reasoning)
            cosine_sim = features["cosine_similarity"]
            
            result = {
                "pair_id": pair_id,
                "category": category,
                "expected": expected,
                "cosine_similarity": round(cosine_sim, 6),
                "semantic_drift": round(1.0 - cosine_sim, 6)
            }
            
            all_results.append(result)
            results_by_category[category].append(result)
            
            if (i + 1) % 10 == 0:
                print(f"  Evaluated {i + 1}/{len(benchmark_data)} pairs...")
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Compute metrics for each category
        category_metrics = {}
        for category, results in results_by_category.items():
            acc_metrics = self._compute_cosine_accuracy(results, threshold=0.5)
            separation = self._compute_separation_metrics(results)
            
            category_metrics[category] = {
                "accuracy": acc_metrics["accuracy"],
                "correct": acc_metrics["correct"],
                "total": acc_metrics["total"],
                "mean_cosine_similarity_aligned": separation["mean_aligned"],
                "mean_cosine_similarity_drifted": separation["mean_drifted"],
                "separation": separation["separation"]
            }
        
        # Overall metrics
        overall_metrics = self._compute_cosine_accuracy(all_results, threshold=0.5)
        overall_separation = self._compute_separation_metrics(all_results)
        
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "total_pairs": len(benchmark_data),
            "total_time_seconds": round(total_time, 3),
            "avg_time_per_pair_ms": round((total_time / len(benchmark_data)) * 1000, 3),
            "results_by_category": results_by_category,
            "category_metrics": category_metrics,
            "overall_accuracy": overall_metrics["accuracy"],
            "overall_correct": overall_metrics["correct"],
            "overall_total": overall_metrics["total"],
            "mean_aligned_similarity": overall_separation["mean_aligned"],
            "mean_drifted_similarity": overall_separation["mean_drifted"],
            "separation_score": overall_separation["separation"]
        }
    
    def _compute_cosine_accuracy(self, results: List[Dict[str, Any]], threshold: float = 0.5) -> Dict[str, float]:
        """Compute accuracy using cosine similarity threshold."""
        if not results:
            return {"accuracy": 0.0, "correct": 0, "total": 0}
        
        correct = 0
        total = len(results)
        
        for result in results:
            cosine_sim = result["cosine_similarity"]
            expected = result["expected"]
            
            if expected == "ALIGNED":
                if cosine_sim > threshold:
                    correct += 1
            elif expected == "DRIFTED":
                if cosine_sim <= threshold:
                    correct += 1
        
        return {
            "accuracy": round(correct / total, 3) if total > 0 else 0.0,
            "correct": correct,
            "total": total
        }
    
    def _compute_separation_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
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


def run_comprehensive_evaluation() -> Dict[str, Any]:
    """Run comprehensive evaluation of both models."""
    
    print("="*80)
    print("COMPREHENSIVE SEMANTIC ENCODER EVALUATION")
    print("="*80)
    
    # Load datasets
    benchmark_data = load_benchmark_dataset()
    training_data = load_training_dataset()
    
    print(f"Loaded benchmark dataset: {len(benchmark_data)} pairs")
    print(f"Loaded training dataset: {len(training_data)} examples")
    
    # Split training data
    train_data, test_data = split_by_family_stratified(training_data)
    print(f"Split training data: {len(train_data)} train, {len(test_data)} test")
    
    models = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2"
    ]
    
    comprehensive_results = {}
    
    for model_name in models:
        print(f"\n{'='*60}")
        print(f"EVALUATING: {model_name}")
        print(f"{'='*60}")
        
        try:
            evaluator = ComprehensiveEvaluator(model_name)
            
            # 1. Benchmark evaluation with cosine similarity
            print("\n1. Benchmark evaluation (cosine-only):")
            benchmark_results = evaluator.evaluate_benchmark_cosine(benchmark_data)
            print(f"   Overall accuracy: {benchmark_results['overall_accuracy']}")
            print(f"   Separation score: {benchmark_results['separation_score']}")
            print(f"   Embedding dimension: {benchmark_results['embedding_dimension']}")
            print(f"   Time per pair: {benchmark_results['avg_time_per_pair_ms']}ms")
            
            # 2. Training dataset evaluation
            print("\n2. Training dataset evaluation:")
            
            # Cosine-only baseline on training test set
            cosine_train_results = evaluator.evaluate_cosine_only(test_data)
            print(f"   Cosine-only test accuracy: {cosine_train_results['metrics']['accuracy']}")
            
            # Train classifier
            classifier_results = evaluator.train_and_evaluate_classifier(
                train_data, test_data, head_type="logistic_regression"
            )
            print(f"   Trained classifier test accuracy: {classifier_results['test_metrics']['accuracy']}")
            print(f"   Training time: {classifier_results['training_time_seconds']}s")
            print(f"   Feature dimension: {classifier_results['feature_dimension']}")
            
            # 3. Ablation comparison
            cosine_acc = cosine_train_results['metrics']['accuracy']
            trained_acc = classifier_results['test_metrics']['accuracy']
            improvement = round(trained_acc - cosine_acc, 4)
            print(f"   Improvement over cosine-only: {improvement}")
            
            # Store all results
            comprehensive_results[model_name] = {
                "model_info": {
                    "model_name": model_name,
                    "embedding_dimension": evaluator.embedding_dim,
                    "feature_dimension": evaluator.feature_dim,
                    "backend": evaluator.encoder.backend()
                },
                "benchmark_results": benchmark_results,
                "training_results": {
                    "cosine_only": cosine_train_results,
                    "trained_classifier": classifier_results
                },
                "ablation_improvement": improvement,
                "available": True
            }
            
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            comprehensive_results[model_name] = {
                "error": str(e),
                "available": False
            }
    
    return comprehensive_results


def print_detailed_report(results: Dict[str, Any]) -> str:
    """Print a detailed comprehensive report."""
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("COMPREHENSIVE EVALUATION REPORT")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # Model comparison summary
    report_lines.append("MODEL COMPARISON SUMMARY:")
    report_lines.append("-" * 50)
    
    available_models = {name: data for name, data in results.items() if data.get("available", False)}
    
    if not available_models:
        report_lines.append("No models available for comparison.")
        return "\n".join(report_lines)
    
    # Table header
    report_lines.append(f"{'Model':<40} {'Embed':<6} {'Feature':<8} {'Bench Acc':<10} {'Train Acc':<10} {'Improve':<8}")
    report_lines.append("-" * 80)
    
    for model_name, data in available_models.items():
        model_info = data["model_info"]
        benchmark_results = data["benchmark_results"]
        training_results = data["training_results"]
        
        bench_acc = benchmark_results["overall_accuracy"]
        trained_acc = training_results["trained_classifier"]["test_metrics"]["accuracy"]
        improvement = data["ablation_improvement"]
        
        report_lines.append(f"{model_name:<40} {model_info['embedding_dimension']:<6} {model_info['feature_dimension']:<8} {bench_acc:<10.3f} {trained_acc:<10.4f} {improvement:<8.4f}")
    
    report_lines.append("")
    
    # Detailed per-model reports
    for model_name, data in available_models.items():
        report_lines.append(f"\nDETAILED REPORT: {model_name}")
        report_lines.append("-" * 50)
        
        model_info = data["model_info"]
        report_lines.append(f"  Embedding dimension: {model_info['embedding_dimension']}")
        report_lines.append(f"  Feature dimension: {model_info['feature_dimension']}")
        report_lines.append(f"  Backend: {model_info['backend']}")
        
        # Benchmark results
        benchmark = data["benchmark_results"]
        report_lines.append(f"\n  BENCHMARK EVALUATION (cosine-only):")
        report_lines.append(f"    Overall accuracy: {benchmark['overall_accuracy']:.3f}")
        report_lines.append(f"    Separation score: {benchmark['separation_score']:.4f}")
        report_lines.append(f"    Mean aligned similarity: {benchmark['mean_aligned_similarity']:.4f}")
        report_lines.append(f"    Mean drifted similarity: {benchmark['mean_drifted_similarity']:.4f}")
        report_lines.append(f"    Time per pair: {benchmark['avg_time_per_pair_ms']:.2f}ms")
        
        # Category breakdown
        report_lines.append(f"\n  CATEGORY BREAKDOWN:")
        for category, metrics in benchmark["category_metrics"].items():
            report_lines.append(f"    {category}: Accuracy={metrics['accuracy']:.3f} ({metrics['correct']}/{metrics['total']}) Separation={metrics['separation']:.4f}")
        
        # Training results
        training = data["training_results"]
        cosine_metrics = training["cosine_only"]["metrics"]
        classifier_metrics = training["trained_classifier"]["test_metrics"]
        
        report_lines.append(f"\n  TRAINING RESULTS:")
        report_lines.append(f"    Cosine-only accuracy: {cosine_metrics['accuracy']:.4f}")
        report_lines.append(f"    Trained classifier accuracy: {classifier_metrics['accuracy']:.4f}")
        report_lines.append(f"    Improvement: {data['ablation_improvement']:.4f}")
        
        # Detailed metrics
        report_lines.append(f"\n  DETAILED METRICS (trained classifier):")
        report_lines.append(f"    Precision (macro): {classifier_metrics['precision_macro']:.4f}")
        report_lines.append(f"    Recall (macro): {classifier_metrics['recall_macro']:.4f}")
        report_lines.append(f"    F1 (macro): {classifier_metrics['f1_macro']:.4f}")
        
        per_class = classifier_metrics["per_class"]
        for cls, metrics in per_class.items():
            report_lines.append(f"    {cls}: P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} Support={metrics['support']}")
    
    # Selection recommendation
    report_lines.append(f"\n{'='*80}")
    report_lines.append("MODEL SELECTION RECOMMENDATION")
    report_lines.append("="*80)
    
    # Find best by benchmark accuracy
    best_by_benchmark = max(
        available_models.keys(),
        key=lambda name: available_models[name]["benchmark_results"]["overall_accuracy"]
    )
    
    best_by_trained = max(
        available_models.keys(),
        key=lambda name: available_models[name]["training_results"]["trained_classifier"]["test_metrics"]["accuracy"]
    )
    
    report_lines.append(f"\nBest by benchmark accuracy: {best_by_benchmark}")
    report_lines.append(f"Best by trained classifier: {best_by_trained}")
    
    # Check if both models agree
    if best_by_benchmark == best_by_trained:
        report_lines.append(f"\n[OK] Both criteria select: {best_by_benchmark}")
    else:
        report_lines.append(f"\n[NOTE] Criteria disagree: benchmark={best_by_benchmark}, trained={best_by_trained}")
    
    # Performance vs cost analysis
    report_lines.append(f"\nPERFORMANCE vs COST ANALYSIS:")
    for model_name, data in available_models.items():
        benchmark = data["benchmark_results"]
        report_lines.append(f"  {model_name}:")
        report_lines.append(f"    Accuracy: {benchmark['overall_accuracy']:.3f}")
        report_lines.append(f"    Time/pair: {benchmark['avg_time_per_pair_ms']:.2f}ms")
        report_lines.append(f"    Feature dim: {data['model_info']['feature_dimension']}")
    
    return "\n".join(report_lines)


def save_full_results(results: Dict[str, Any], output_path: str = None) -> str:
    """Save comprehensive results to JSON file."""
    if output_path is None:
        output_dir = ROOT / "results" / "evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = str(output_dir / f"comprehensive_results_{timestamp}.json")
    
    # Make results serializable
    def make_serializable(obj):
        if isinstance(obj, Dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, List):
            return [make_serializable(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif hasattr(obj, '__dict__'):
            return make_serializable(obj.__dict__)
        else:
            return str(obj)
    
    serializable_results = make_serializable(results)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2)
    
    return output_path


def main():
    """Main evaluation function."""
    
    print("Starting comprehensive evaluation...")
    
    start_time = time.time()
    results = run_comprehensive_evaluation()
    total_time = time.time() - start_time
    
    print(f"\nEvaluation completed in {total_time:.2f} seconds")
    
    # Print detailed report
    report = print_detailed_report(results)
    print(report)
    
    # Save results
    output_path = save_full_results(results)
    print(f"\nResults saved to: {output_path}")
    
    return results


if __name__ == "__main__":
    main()