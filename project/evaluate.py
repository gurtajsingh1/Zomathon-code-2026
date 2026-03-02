"""
Evaluation Module for CSAO Rail Recommendation System
Provides offline and online evaluation metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, 
    average_precision_score, ndcg_score, f1_score,
    confusion_matrix, classification_report
)
from typing import Dict, List, Tuple
import json
from datetime import datetime


class EvaluationMetrics:
    """Calculate various evaluation metrics"""
    
    @staticmethod
    def calculate_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate AUC-ROC"""
        return roc_auc_score(y_true, y_pred)
    
    @staticmethod
    def calculate_precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
        """Calculate Precision@K"""
        top_k_indices = np.argsort(y_pred)[-k:]
        y_true_binary = (y_true > 0.5).astype(int)
        tp = np.sum(y_true_binary[top_k_indices])
        return tp / k
    
    @staticmethod
    def calculate_recall_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
        """Calculate Recall@K"""
        top_k_indices = np.argsort(y_pred)[-k:]
        y_true_binary = (y_true > 0.5).astype(int)
        tp = np.sum(y_true_binary[top_k_indices])
        total_positives = np.sum(y_true_binary)
        return tp / max(total_positives, 1)
    
    @staticmethod
    def calculate_ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
        """Calculate NDCG@K"""
        return ndcg_score([y_true], [y_pred], k=k)
    
    @staticmethod
    def calculate_mrr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Reciprocal Rank"""
        # Sort by predicted score descending
        sorted_indices = np.argsort(y_pred)[::-1]
        y_true_binary = (y_true > 0.5).astype(int)
        
        for i, idx in enumerate(sorted_indices):
            if y_true_binary[idx] == 1:
                return 1.0 / (i + 1)
        return 0.0
    
    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, k_values: List[int] = [3, 5, 8, 10]) -> Dict:
        """Calculate all evaluation metrics"""
        
        metrics = {
            'auc_roc': float(EvaluationMetrics.calculate_auc(y_true, y_pred)),
            'average_precision': float(average_precision_score(y_true, y_pred)),
            'mrr': float(EvaluationMetrics.calculate_mrr(y_true, y_pred))
        }
        
        # K-specific metrics
        metrics['precision_at_k'] = {}
        metrics['recall_at_k'] = {}
        metrics['ndcg_at_k'] = {}
        
        for k in k_values:
            metrics['precision_at_k'][f'@{k}'] = float(
                EvaluationMetrics.calculate_precision_at_k(y_true, y_pred, k)
            )
            metrics['recall_at_k'][f'@{k}'] = float(
                EvaluationMetrics.calculate_recall_at_k(y_true, y_pred, k)
            )
            metrics['ndcg_at_k'][f'@{k}'] = float(
                EvaluationMetrics.calculate_ndcg_at_k(y_true, y_pred, k)
            )
        
        return metrics


class BusinessMetrics:
    """Calculate business impact metrics"""
    
    @staticmethod
    def calculate_acceptance_rate(recommended_items: List, added_items: List) -> float:
        """Calculate add-on acceptance rate"""
        if len(recommended_items) == 0:
            return 0.0
        recommended_ids = set(recommended_items)
        added_ids = set(added_items)
        return len(recommended_ids.intersection(added_ids)) / len(recommended_ids)
    
    @staticmethod
    def calculate_ctr(clicks: int, impressions: int) -> float:
        """Calculate Click-Through Rate"""
        if impressions == 0:
            return 0.0
        return clicks / impressions
    
    @staticmethod
    def calculate_aov_lift(original_aov: float, new_aov: float) -> float:
        """Calculate AOV lift percentage"""
        if original_aov == 0:
            return 0.0
        return ((new_aov - original_aov) / original_aov) * 100
    
    @staticmethod
    def calculate_c2o_rate(completed_orders: int, carts_created: int) -> float:
        """Calculate Cart-to-Order rate"""
        if carts_created == 0:
            return 0.0
        return completed_orders / carts_created
    
    @staticmethod
    def estimate_business_impact(
        model_metrics: Dict,
        baseline_metrics: Dict,
        total_orders: int,
        avg_order_value: float
    ) -> Dict:
        """Estimate business impact of recommendations"""
        
        # Calculate projected AOV lift
        acceptance_rate = model_metrics.get('precision_at_k', {}).get('@5', 0)
        avg_addon_value = avg_order_value * 0.25  # Assume add-ons are ~25% of order
        
        # Additional revenue per order
        additional_revenue_per_order = acceptance_rate * avg_addon_value
        
        # Total projected impact
        projected_additional_revenue = additional_revenue_per_order * total_orders
        aov_lift_pct = (additional_revenue_per_order / avg_order_value) * 100
        
        impact = {
            'projected_additional_revenue': float(projected_additional_revenue),
            'aov_lift_percentage': float(aov_lift_pct),
            'acceptance_rate_projected': float(acceptance_rate),
            'avg_additional_value_per_order': float(additional_revenue_per_order),
            'total_orders_analyzed': int(total_orders),
            'baseline_aov': float(avg_order_value)
        }
        
        return impact


class SegmentAnalysis:
    """Analyze model performance by segments"""
    
    @staticmethod
    def analyze_by_user_segment(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Analyze performance by user segment"""
        
        segments = df['user_segment'].unique() if 'user_segment' in df.columns else ['all']
        results = {}
        
        for segment in segments:
            if segment == 'all':
                mask = np.ones(len(y_true), dtype=bool)
            else:
                mask = df['user_segment'] == segment
            
            if np.sum(mask) > 0:
                segment_metrics = EvaluationMetrics.calculate_all_metrics(
                    y_true[mask], y_pred[mask]
                )
                results[str(segment)] = segment_metrics
        
        return results
    
    @staticmethod
    def analyze_by_meal_time(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Analyze performance by meal time"""
        
        if 'meal_time' not in df.columns:
            return {}
        
        meal_times = df['meal_time'].unique()
        results = {}
        
        for meal_time in meal_times:
            mask = df['meal_time'] == meal_time
            if np.sum(mask) > 0:
                segment_metrics = EvaluationMetrics.calculate_all_metrics(
                    y_true[mask], y_pred[mask]
                )
                results[str(meal_time)] = segment_metrics
        
        return results
    
    @staticmethod
    def analyze_by_cart_value(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Analyze performance by cart value segments"""
        
        if 'cart_total_value' not in df.columns:
            return {}
        
        # Define cart value buckets
        buckets = [
            ('low', 0, 200),
            ('medium', 200, 500),
            ('high', 500, float('inf'))
        ]
        
        results = {}
        
        for name, low, high in buckets:
            mask = (df['cart_total_value'] >= low) & (df['cart_total_value'] < high)
            if np.sum(mask) > 0:
                segment_metrics = EvaluationMetrics.calculate_all_metrics(
                    y_true[mask], y_pred[mask]
                )
                results[name] = segment_metrics
        
        return results


class ModelEvaluator:
    """Complete model evaluation"""
    
    def __init__(self, model, feature_engineer=None):
        self.model = model
        self.feature_engineer = feature_engineer
        
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Evaluate model on test data"""
        
        # Get predictions
        y_pred = self.model.predict(X)
        y_true = y.values
        
        # Calculate metrics
        metrics = EvaluationMetrics.calculate_all_metrics(y_true, y_pred)
        
        # Add timestamp
        metrics['evaluation_timestamp'] = datetime.now().isoformat()
        
        return metrics
    
    def evaluate_with_segments(self, X: pd.DataFrame, y: pd.Series, df: pd.DataFrame) -> Dict:
        """Evaluate model with segment analysis"""
        
        y_pred = self.model.predict(X)
        y_true = y.values
        
        # Overall metrics
        results = {
            'overall': EvaluationMetrics.calculate_all_metrics(y_true, y_pred)
        }
        
        # Segment analysis
        if 'user_segment' in df.columns:
            results['by_user_segment'] = SegmentAnalysis.analyze_by_user_segment(
                df, y_true, y_pred
            )
        
        if 'meal_time' in df.columns:
            results['by_meal_time'] = SegmentAnalysis.analyze_by_meal_time(
                df, y_true, y_pred
            )
        
        if 'cart_total_value' in df.columns:
            results['by_cart_value'] = SegmentAnalysis.analyze_by_cart_value(
                df, y_true, y_pred
            )
        
        return results
    
    def error_analysis(self, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> Dict:
        """Perform error analysis"""
        
        y_pred = self.model.predict(X)
        y_true = y.values
        
        # Create binary predictions
        y_pred_binary = (y_pred >= threshold).astype(int)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred_binary)
        
        # Classification report
        report = classification_report(y_true, y_pred_binary, output_dict=True)
        
        # Analyze errors
        errors = {
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'prediction_distribution': {
                'mean': float(np.mean(y_pred)),
                'std': float(np.std(y_pred)),
                'min': float(np.min(y_pred)),
                'max': float(np.max(y_pred)),
                'median': float(np.median(y_pred))
            }
        }
        
        return errors


def run_evaluation(model_path: str = 'models/recommendation_model.pkl',
                   test_data_path: str = 'data/training_data.csv'):
    """Run complete evaluation"""
    
    print("Loading model and data...")
    from model import RecommendationModel
    
    model = RecommendationModel.load(model_path)
    df = pd.read_csv(test_data_path)
    
    # Prepare features
    exclude_cols = ['label', 'order_id', 'user_id', 'restaurant_id', 'item_id']
    feature_cols = [c for c in df.columns if c not in exclude_cols 
                   and df[c].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X = df[feature_cols]
    y = df['label']
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    
    print("\nOverall Metrics:")
    metrics = evaluator.evaluate(X, y)
    for key, value in metrics.items():
        if isinstance(value, dict):
            print(f"\n{key}:")
            for k, v in value.items():
                print(f"  {k}: {v:.4f}")
        else:
            print(f"{key}: {value}")
    
    # Save metrics
    with open('output/evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\nMetrics saved to output/evaluation_metrics.json")
    
    return metrics


if __name__ == '__main__':
    run_evaluation()

