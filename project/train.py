"""
Training Pipeline for CSAO Rail Recommendation System
Orchestrates data generation, feature engineering, and model training
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_PARAMS, TRAIN_TEST_SPLIT, RANDOM_SEED
from data_generator import generate_and_save_data, DataGenerator
from feature_engineering import FeatureEngineer
from model import RecommendationModel, train_model


def setup_directories():
    """Create necessary directories"""
    dirs = ['data', 'models', 'output', 'logs']
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def generate_data(n_orders=50000, n_users=10000, n_restaurants=500):
    """Generate training data"""
    print("=" * 60)
    print("STEP 1: Data Generation")
    print("=" * 60)
    
    generator = DataGenerator(n_users=n_users, n_restaurants=n_restaurants)
    training_data = generator.generate_training_data(n_orders=n_orders)
    
    # Save data
    output_dir = 'data'
    training_data.to_csv(f'{output_dir}/training_data.csv', index=False)
    generator.users.to_csv(f'{output_dir}/users.csv', index=False)
    generator.restaurants.to_csv(f'{output_dir}/restaurants.csv', index=False)
    generator.items.to_csv(f'{output_dir}/items.csv', index=False)
    
    print(f"Data generation complete!")
    print(f"  - Training samples: {len(training_data)}")
    print(f"  - Positive samples: {training_data['label'].sum()} ({training_data['label'].mean()*100:.2f}%)")
    
    return generator, training_data


def prepare_features(training_data):
    """Prepare and engineer features"""
    print("\n" + "=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)
    
    # Initialize feature engineer
    fe = FeatureEngineer()
    fe.fit(training_data)
    
    # Transform data
    X = fe.transform(training_data)
    
    # Save feature engineer
    fe.save('models/feature_engineer.pkl')
    
    print(f"Feature engineering complete!")
    print(f"  - Number of features: {len(fe.get_feature_names())}")
    
    return fe, X


def train(X, y):
    """Train the model"""
    print("\n" + "=" * 60)
    print("STEP 3: Model Training")
    print("=" * 60)
    
    # Split data
    from sklearn.model_selection import train_test_split
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    
    # Train model
    model = RecommendationModel(params=MODEL_PARAMS)
    
    # Use validation set for early stopping
    import lightgbm as lgb
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model.model = lgb.train(
        MODEL_PARAMS,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        num_boost_round=1000,
        callbacks=[
            lgb.early_stopping(50),
            lgb.log_evaluation(100)
        ]
    )
    
    model.feature_names = list(X.columns)
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    from sklearn.metrics import roc_auc_score
    val_auc = roc_auc_score(y_val, y_pred)
    print(f"\nValidation AUC: {val_auc:.4f}")
    
    # Feature importance
    importance = model.get_feature_importance()
    print("\nTop 15 Feature Importances:")
    print(importance.head(15).to_string())
    
    # Save model
    model.save('models/recommendation_model.pkl')
    print("\nModel saved to models/recommendation_model.pkl")
    
    return model, importance, val_auc


def evaluate_model(model, X, y):
    """Evaluate model on test set"""
    print("\n" + "=" * 60)
    print("STEP 4: Model Evaluation")
    print("=" * 60)
    
    from sklearn.metrics import (
        roc_auc_score, precision_score, recall_score, 
        average_precision_score, ndcg_score
    )
    
    y_pred = model.predict(X)
    
    # Calculate metrics
    auc = roc_auc_score(y, y_pred)
    ap = average_precision_score(y, y_pred)
    
    # Precision@K, Recall@K
    from sklearn.metrics import precision_recall_curve
    
    precisions = []
    recalls = []
    ndcgs = []
    
    for k in [3, 5, 8, 10]:
        # Get top K predictions
        top_k_indices = np.argsort(y_pred)[-k:]
        
        # Calculate precision@K
        y_true_binary = (y > 0.5).astype(int)
        tp = sum(y_true_binary[top_k_indices])
        precision_k = tp / k
        precisions.append(precision_k)
        
        # Recall@K
        total_positives = sum(y_true_binary)
        recall_k = tp / max(total_positives, 1)
        recalls.append(recall_k)
        
        # NDCG@K
        ndcg_k = ndcg_score([y], [y_pred], k=k)
        ndcgs.append(ndcg_k)
    
    # Print results
    print(f"\nModel Performance Metrics:")
    print(f"  AUC-ROC: {auc:.4f}")
    print(f"  Average Precision: {ap:.4f}")
    print(f"\n  K=3:  Precision={precisions[0]:.4f}, Recall={recalls[0]:.4f}, NDCG={ndcgs[0]:.4f}")
    print(f"  K=5:  Precision={precisions[1]:.4f}, Recall={recalls[1]:.4f}, NDCG={ndcgs[1]:.4f}")
    print(f"  K=8:  Precision={precisions[2]:.4f}, Recall={recalls[2]:.4f}, NDCG={ndcgs[2]:.4f}")
    print(f"  K=10: Precision={precisions[3]:.4f}, Recall={recalls[3]:.4f}, NDCG={ndcgs[3]:.4f}")
    
    # Save metrics
    metrics = {
        'auc': float(auc),
        'average_precision': float(ap),
        'precision_at_k': {k: precisions[i] for i, k in enumerate([3, 5, 8, 10])},
        'recall_at_k': {k: recalls[i] for i, k in enumerate([3, 5, 8, 10])},
        'ndcg_at_k': {k: ndcgs[i] for i, k in enumerate([3, 5, 8, 10])},
        'timestamp': datetime.now().isoformat()
    }
    
    with open('output/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\nMetrics saved to output/metrics.json")
    
    return metrics


def run_pipeline(args):
    """Main training pipeline"""
    
    print("=" * 60)
    print("CSAO Rail Recommendation System - Training Pipeline")
    print("=" * 60)
    print(f"Start time: {datetime.now()}")
    
    # Setup
    setup_directories()
    
    # Step 1: Generate data
    if args.regenerate_data or not os.path.exists('data/training_data.csv'):
        generator, training_data = generate_data(
            n_orders=args.n_orders,
            n_users=args.n_users,
            n_restaurants=args.n_restaurants
        )
    else:
        print("Loading existing data...")
        training_data = pd.read_csv('data/training_data.csv')
        generator = None
    
    # Step 2: Prepare features
    feature_cols = [c for c in training_data.columns 
                   if c not in ['label', 'order_id', 'user_id', 'restaurant_id', 'item_id']]
    X = training_data[feature_cols]
    y = training_data['label']
    
    # Step 3: Train model
    model, importance, val_auc = train(X, y)
    
    # Step 4: Evaluate
    # Use same data for demonstration (in production, use holdout set)
    metrics = evaluate_model(model, X, y)
    
    # Save feature importance
    importance.to_csv('output/feature_importance.csv', index=False)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"End time: {datetime.now()}")
    print("=" * 60)
    
    return model, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train CSAO Recommendation Model')
    parser.add_argument('--n-orders', type=int, default=30000, help='Number of orders to generate')
    parser.add_argument('--n-users', type=int, default=5000, help='Number of users')
    parser.add_argument('--n-restaurants', type=int, default=300, help='Number of restaurants')
    parser.add_argument('--regenerate-data', action='store_true', help='Regenerate data')
    
    args = parser.parse_args()
    
    run_pipeline(args)

