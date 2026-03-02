"""
ML Model for CSAO Rail Recommendation System
Uses LightGBM for fast training and inference
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, ndcg_score
import joblib
import os
from config import MODEL_PARAMS, NUM_RECOMMENDATIONS, TOP_K_METRICS


class RecommendationModel:
    """LightGBM-based recommendation model"""
    
    def __init__(self, params=None):
        self.params = params or MODEL_PARAMS
        self.model = None
        self.feature_names = []
        self.categorical_features = []
        
    def fit(self, X, y, validation_split=0.2, n_folds=1):
        """Train the model"""
        
        self.feature_names = list(X.columns)
        
        # Handle categorical features
        cat_features = ['user_segment', 'restaurant_cuisine', 'restaurant_price_range', 
                       'meal_time', 'item_category']
        self.categorical_features = [f for f in cat_features if f in self.feature_names]
        
        if n_folds > 1:
            # K-fold cross training
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
            models = []
            
            for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
                print(f"Training fold {fold + 1}/{n_folds}")
                
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                train_data = lgb.Dataset(
                    X_train, label=y_train,
                    categorical_feature=self.categorical_features
                )
                val_data = lgb.Dataset(
                    X_val, label=y_val,
                    categorical_feature=self.categorical_features,
                    reference=train_data
                )
                
                model = lgb.train(
                    self.params,
                    train_data,
                    valid_sets=[train_data, val_data],
                    valid_names=['train', 'valid'],
                    num_boost_round=1000,
                    callbacks=[
                        lgb.early_stopping(50),
                        lgb.log_evaluation(100)
                    ]
                )
                models.append(model)
            
            self.model = models
            
        else:
            # Single train-val split
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split, 
                stratify=y, random_state=42
            )
            
            train_data = lgb.Dataset(
                X_train, label=y_train,
                categorical_feature=self.categorical_features
            )
            val_data = lgb.Dataset(
                X_val, label=y_val,
                categorical_feature=self.categorical_features,
                reference=train_data
            )
            
            self.model = lgb.train(
                self.params,
                train_data,
                valid_sets=[train_data, val_data],
                valid_names=['train', 'valid'],
                num_boost_round=1000,
                callbacks=[
                    lgb.early_stopping(50),
                    lgb.log_evaluation(100)
                ]
            )
        
        return self
    
    def predict(self, X):
        """Predict probabilities"""
        
        if isinstance(self.model, list):
            # Average predictions from all folds
            predictions = np.zeros(len(X))
            for model in self.model:
                predictions += model.predict(X)
            predictions /= len(self.model)
        else:
            predictions = self.model.predict(X)
        
        return predictions
    
    def predict_for_items(self, features_df):
        """Predict scores for candidate items"""
        
        # Ensure all feature columns exist
        for col in self.feature_names:
            if col not in features_df.columns:
                features_df[col] = 0
        
        # Select only the features used in training
        X = features_df[self.feature_names]
        
        # Predict
        scores = self.predict(X)
        
        return scores
    
    def get_feature_importance(self):
        """Get feature importance scores"""
        
        if isinstance(self.model, list):
            importance = np.zeros(len(self.feature_names))
            for model in self.model:
                importance += model.feature_importance(importance_type='gain')
            importance /= len(self.model)
        else:
            importance = self.model.feature_importance(importance_type='gain')
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def save(self, path):
        """Save model to disk"""
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if isinstance(self.model, list):
            # Save all fold models
            joblib.dump({
                'models': self.model,
                'feature_names': self.feature_names,
                'categorical_features': self.categorical_features,
                'params': self.params
            }, path)
        else:
            joblib.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'categorical_features': self.categorical_features,
                'params': self.params
            }, path)
    
    @classmethod
    def load(cls, path):
        """Load model from disk"""
        
        data = joblib.load(path)
        instance = cls(params=data.get('params'))
        
        if isinstance(data.get('models'), list):
            instance.model = data['models']
        else:
            instance.model = data['model']
        
        instance.feature_names = data['feature_names']
        instance.categorical_features = data.get('categorical_features', [])
        
        return instance


class RankingModel:
    """Model for ranking candidate items"""
    
    def __init__(self):
        self.model = None
        self.item_features = []
        
    def prepare_features(self, cart_features, candidate_item, user_features, 
                        restaurant_features, context_features):
        """Prepare features for a single candidate item"""
        
        features = {}
        
        # User features
        features['user_total_orders'] = user_features.get('user_total_orders', 0)
        features['user_avg_order_value'] = user_features.get('user_avg_order_value', 0)
        features['user_order_frequency_per_week'] = user_features.get('user_order_frequency_per_week', 0)
        features['user_offer_sensitivity'] = user_features.get('user_offer_sensitivity', 0.5)
        
        # User segment encoding
        segment = user_features.get('user_segment', 'regular')
        features['user_segment_budget'] = int(segment == 'budget')
        features['user_segment_premium'] = int(segment == 'premium')
        features['user_segment_regular'] = int(segment == 'regular')
        
        # Restaurant features
        features['restaurant_rating'] = restaurant_features.get('restaurant_rating', 4.0)
        features['restaurant_is_chain'] = int(restaurant_features.get('restaurant_is_chain', False))
        
        price_range = restaurant_features.get('restaurant_price_range', 'mid_range')
        features['restaurant_price_budget'] = int(price_range == 'budget')
        features['restaurant_price_premium'] = int(price_range == 'premium')
        
        # Cart features
        features['cart_total_value'] = cart_features.get('cart_total_value', 0)
        features['cart_item_count'] = cart_features.get('cart_item_count', 0)
        features['cart_main_dish_count'] = cart_features.get('cart_main_dish_count', 0)
        features['cart_beverage_count'] = cart_features.get('cart_beverage_count', 0)
        features['cart_dessert_count'] = cart_features.get('cart_dessert_count', 0)
        features['cart_appetizer_count'] = cart_features.get('cart_appetizer_count', 0)
        features['cart_veg_item_count'] = cart_features.get('cart_veg_item_count', 0)
        features['cart_non_veg_item_count'] = cart_features.get('cart_non_veg_item_count', 0)
        features['cart_avg_item_price'] = cart_features.get('cart_avg_item_price', 0)
        features['cart_max_item_price'] = cart_features.get('cart_max_item_price', 0)
        
        # Context features
        features['hour_of_day'] = context_features.get('hour_of_day', 12)
        features['day_of_week'] = context_features.get('day_of_week', 0)
        features['is_weekend'] = int(context_features.get('is_weekend', False))
        
        meal_time = context_features.get('meal_time', 'lunch')
        features['meal_time_breakfast'] = int(meal_time == 'breakfast')
        features['meal_time_lunch'] = int(meal_time == 'lunch')
        features['meal_time_dinner'] = int(meal_time == 'dinner')
        features['meal_time_late_night'] = int(meal_time == 'late_night')
        
        # Item features
        features['item_price'] = candidate_item.get('item_price', 0)
        features['item_is_veg'] = int(candidate_item.get('item_is_veg', True))
        features['item_popularity_score'] = candidate_item.get('item_popularity_score', 0.5)
        features['item_margin'] = candidate_item.get('item_margin', 0.3)
        
        category = candidate_item.get('item_category', 'main_dish')
        features['item_category_beverage'] = int(category == 'beverage')
        features['item_category_dessert'] = int(category == 'dessert')
        features['item_category_appetizer'] = int(category == 'appetizer')
        features['item_category_side_dish'] = int(category == 'side_dish')
        features['item_category_main_dish'] = int(category == 'main_dish')
        
        # Compatibility features
        cart_total = max(cart_features.get('cart_total_value', 1), 1)
        features['item_price_to_cart_ratio'] = candidate_item.get('item_price', 0) / cart_total
        features['compatibility_score'] = candidate_item.get('compatibility_score', 0.5)
        
        # Category completeness features
        features['cart_missing_beverage'] = int(
            cart_features.get('cart_beverage_count', 0) == 0 and category == 'beverage'
        )
        features['cart_missing_dessert'] = int(
            cart_features.get('cart_dessert_count', 0) == 0 and category == 'dessert'
        )
        features['cart_missing_appetizer'] = int(
            cart_features.get('cart_appetizer_count', 0) == 0 and category == 'appetizer'
        )
        
        # Meal time matching
        features['meal_time_match_beverage'] = int(
            category == 'beverage' and meal_time in ['lunch', 'dinner']
        )
        features['meal_time_match_dessert'] = int(
            category == 'dessert' and meal_time == 'dinner'
        )
        
        # Cuisine matching
        item_cuisine = candidate_item.get('item_cuisine', '')
        rest_cuisine = restaurant_features.get('restaurant_cuisine', '')
        features['cuisine_match'] = int(item_cuisine == rest_cuisine)
        
        return features
    
    def rank_items(self, cart_features, candidate_items, user_features, 
                   restaurant_features, context_features, model, top_n=10):
        """Rank candidate items and return top N recommendations"""
        
        if not candidate_items:
            return []
        
        # Prepare features for all candidates
        features_list = []
        for item in candidate_items:
            features = self.prepare_features(
                cart_features, item, user_features, 
                restaurant_features, context_features
            )
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        
        # Get predictions
        scores = model.predict_for_items(features_df)
        
        # Create results with scores
        results = []
        for i, item in enumerate(candidate_items):
            result = item.copy()
            result['score'] = scores[i]
            results.append(result)
        
        # Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results[:top_n]


def train_model(training_data_path, model_output_path):
    """Train the recommendation model"""
    
    print("Loading training data...")
    df = pd.read_csv(training_data_path)
    
    print(f"Training data shape: {df.shape}")
    print(f"Positive samples: {df['label'].sum()} ({df['label'].mean()*100:.2f}%)")
    
    # Define feature columns (exclude IDs and target)
    exclude_cols = ['label', 'order_id', 'user_id', 'restaurant_id', 'item_id', 
                   'cart_items', 'add_ons_added', 'order_datetime']
    
    feature_cols = [c for c in df.columns if c not in exclude_cols 
                   and df[c].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    print(f"Number of features: {len(feature_cols)}")
    
    X = df[feature_cols]
    y = df['label']
    
    # Train model
    print("\nTraining model...")
    model = RecommendationModel()
    model.fit(X, y, validation_split=0.2, n_folds=3)
    
    # Feature importance
    print("\nTop 20 Feature Importances:")
    importance = model.get_feature_importance()
    print(importance.head(20).to_string())
    
    # Save model
    print(f"\nSaving model to {model_output_path}...")
    model.save(model_output_path)
    
    return model, importance


if __name__ == '__main__':
    # Train model with generated data
    from data_generator import generate_and_save_data
    
    print("Generating training data...")
    generate_and_save_data('data')
    
    print("\nTraining model...")
    model, importance = train_model('data/training_data.csv', 'models/recommendation_model.pkl')
    
    print("\nTraining complete!")

