"""
Feature Engineering Pipeline for CSAO Rail Recommendation System
Handles data preprocessing, feature extraction, and transformation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os
from config import (
    USER_FEATURES, RESTAURANT_FEATURES, CART_FEATURES, CONTEXT_FEATURES,
    MEAL_TIMES, USER_SEGMENTS, CUISINE_TYPES, PRICE_RANGES
)


class FeatureEngineer:
    """Feature engineering pipeline for recommendation system"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.feature_columns = []
        self.categorical_features = []
        self.numerical_features = []
        
    def fit(self, df):
        """Fit the feature engineering pipeline"""
        # Identify feature types
        self.categorical_features = [
            'user_segment', 'restaurant_cuisine', 'restaurant_price_range',
            'meal_time', 'city', 'item_category'
        ]
        
        self.numerical_features = [
            # User features
            'user_total_orders', 'user_avg_order_value', 'user_last_order_days_ago',
            'user_order_frequency_per_week', 'user_offer_sensitivity',
            # Restaurant features
            'restaurant_rating', 'restaurant_delivery_time_min', 'restaurant_order_volume',
            'restaurant_avg_item_price',
            # Cart features
            'cart_total_value', 'cart_item_count', 'cart_main_dish_count',
            'cart_beverage_count', 'cart_dessert_count', 'cart_appetizer_count',
            'cart_veg_item_count', 'cart_non_veg_item_count', 'cart_avg_item_price',
            'cart_max_item_price',
            # Context features
            'hour_of_day', 'day_of_week',
            # Item features
            'item_price', 'item_popularity_score', 'item_margin',
            # Compatibility features
            'item_price_to_cart_ratio', 'compatibility_score',
            'cart_missing_beverage', 'cart_missing_dessert', 'cart_missing_appetizer',
            'meal_time_match_beverage', 'meal_time_match_dessert'
        ]
        
        # Fit scalers for numerical features
        for col in self.numerical_features:
            if col in df.columns:
                scaler = StandardScaler()
                scaler.fit(df[[col]].fillna(0))
                self.scalers[col] = scaler
        
        # Fit encoders for categorical features
        for col in self.categorical_features:
            if col in df.columns:
                encoder = LabelEncoder()
                encoder.fit(df[col].fillna('unknown').astype(str))
                self.encoders[col] = encoder
        
        # Build feature list
        self.feature_columns = [c for c in self.numerical_features if c in df.columns]
        self.feature_columns += [f'{c}_encoded' for c in self.categorical_features if c in df.columns]
        
        return self
    
    def transform(self, df):
        """Transform data using fitted pipeline"""
        result = df.copy()
        
        # Scale numerical features
        for col in self.numerical_features:
            if col in df.columns and col in self.scalers:
                result[f'{col}_scaled'] = self.scalers[col].transform(df[[col]].fillna(0))
        
        # Encode categorical features
        for col in self.categorical_features:
            if col in df.columns and col in self.encoders:
                # Handle unseen categories
                known_classes = set(self.encoders[col].classes_)
                result[col] = result[col].apply(lambda x: x if x in known_classes else 'unknown')
                result[f'{col}_encoded'] = self.encoders[col].transform(result[col].fillna('unknown').astype(str))
        
        return result
    
    def fit_transform(self, df):
        """Fit and transform data"""
        self.fit(df)
        return self.transform(df)
    
    def get_feature_names(self):
        """Get list of feature names"""
        return self.feature_columns
    
    def save(self, path):
        """Save feature engineering pipeline"""
        joblib.dump({
            'scalers': self.scalers,
            'encoders': self.encoders,
            'feature_columns': self.feature_columns,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features
        }, path)
    
    @classmethod
    def load(cls, path):
        """Load feature engineering pipeline"""
        data = joblib.load(path)
        instance = cls()
        instance.scalers = data['scalers']
        instance.encoders = data['encoders']
        instance.feature_columns = data['feature_columns']
        instance.categorical_features = data['categorical_features']
        instance.numerical_features = data['numerical_features']
        return instance


class CartFeatureExtractor:
    """Extract features from cart context in real-time"""
    
    @staticmethod
    def extract_cart_features(cart_items):
        """Extract features from list of cart items"""
        if not cart_items:
            return {
                'cart_total_value': 0,
                'cart_item_count': 0,
                'cart_main_dish_count': 0,
                'cart_beverage_count': 0,
                'cart_dessert_count': 0,
                'cart_appetizer_count': 0,
                'cart_side_dish_count': 0,
                'cart_combo_count': 0,
                'cart_veg_item_count': 0,
                'cart_non_veg_item_count': 0,
                'cart_avg_item_price': 0,
                'cart_max_item_price': 0,
                'cart_min_item_price': 0
            }
        
        prices = [item.get('item_price', 0) for item in cart_items]
        
        return {
            'cart_total_value': sum(prices),
            'cart_item_count': len(cart_items),
            'cart_main_dish_count': sum(1 for item in cart_items if item.get('item_category') == 'main_dish'),
            'cart_beverage_count': sum(1 for item in cart_items if item.get('item_category') == 'beverage'),
            'cart_dessert_count': sum(1 for item in cart_items if item.get('item_category') == 'dessert'),
            'cart_appetizer_count': sum(1 for item in cart_items if item.get('item_category') == 'appetizer'),
            'cart_side_dish_count': sum(1 for item in cart_items if item.get('item_category') == 'side_dish'),
            'cart_combo_count': sum(1 for item in cart_items if item.get('item_category') == 'combo'),
            'cart_veg_item_count': sum(1 for item in cart_items if item.get('item_is_veg', True)),
            'cart_non_veg_item_count': sum(1 for item in cart_items if not item.get('item_is_veg', False)),
            'cart_avg_item_price': np.mean(prices),
            'cart_max_item_price': max(prices),
            'cart_min_item_price': min(prices)
        }
    
    @staticmethod
    def extract_missing_categories(cart_items):
        """Identify missing meal components"""
        categories = {item.get('item_category') for item in cart_items}
        
        return {
            'has_main_dish': 'main_dish' in categories,
            'has_beverage': 'beverage' in categories,
            'has_dessert': 'dessert' in categories,
            'has_appetizer': 'appetizer' in categories,
            'has_side_dish': 'side_dish' in categories,
            'missing_beverage': 'beverage' not in categories,
            'missing_dessert': 'dessert' not in categories,
            'missing_appetizer': 'appetizer' not in categories
        }
    
    @staticmethod
    def calculate_compatibility_scores(candidate_items, cart_features, context):
        """Calculate compatibility scores for candidate items"""
        cart_total = cart_features.get('cart_total_value', 0)
        
        for item in candidate_items:
            score = 0.5
            
            # Price compatibility
            item_price = item.get('item_price', 0)
            if cart_total > 0:
                price_ratio = item_price / cart_total
                if 0.1 <= price_ratio <= 0.4:
                    score += 0.25
                elif price_ratio > 0.6:
                    score -= 0.15
            
            # Category completeness bonus
            category = item.get('item_category')
            if category == 'beverage' and cart_features.get('cart_beverage_count', 0) == 0:
                score += 0.2
            elif category == 'dessert' and cart_features.get('cart_dessert_count', 0) == 0:
                if cart_total > 250:
                    score += 0.15
            elif category == 'appetizer' and cart_features.get('cart_appetizer_count', 0) == 0:
                score += 0.15
            
            # Meal time relevance
            meal_time = context.get('meal_time', '')
            if category == 'beverage' and meal_time in ['lunch', 'dinner']:
                score += 0.1
            elif category == 'dessert' and meal_time == 'dinner':
                score += 0.1
            elif category == 'breakfast' and meal_time == 'breakfast':
                score += 0.15
            
            # Cuisine matching
            if item.get('item_cuisine') == context.get('restaurant_cuisine'):
                score += 0.1
            
            item['compatibility_score'] = round(score, 2)
        
        return candidate_items


class ContextFeatureExtractor:
    """Extract contextual features"""
    
    @staticmethod
    def extract_time_features(hour):
        """Extract time-based features"""
        meal_time = 'late_night'
        for mt, (start, end) in MEAL_TIMES.items():
            if start <= hour < end or (start > end and (hour >= start or hour < end)):
                meal_time = mt
                break
        
        return {
            'hour_of_day': hour,
            'meal_time': meal_time,
            'is_breakfast': meal_time == 'breakfast',
            'is_lunch': meal_time == 'lunch',
            'is_dinner': meal_time == 'dinner',
            'is_late_night': meal_time == 'late_night'
        }
    
    @staticmethod
    def extract_user_segment_features(user_data):
        """Extract user segment features"""
        segment = user_data.get('user_segment', 'regular')
        
        return {
            'user_segment': segment,
            'is_budget_segment': segment == 'budget',
            'is_premium_segment': segment == 'premium',
            'is_regular_segment': segment == 'regular',
            'is_occasional_segment': segment == 'occasional'
        }


def prepare_features_for_inference(cart_items, user_data, restaurant_data, context):
    """Prepare feature dict for real-time inference"""
    
    # Extract cart features
    cart_features = CartFeatureExtractor.extract_cart_features(cart_items)
    missing_categories = CartFeatureExtractor.extract_missing_categories(cart_items)
    
    # Extract time features
    hour = context.get('hour', 12)
    time_features = ContextFeatureExtractor.extract_time_features(hour)
    
    # Extract user segment features
    segment_features = ContextFeatureExtractor.extract_user_segment_features(user_data)
    
    # Build feature dict
    features = {}
    
    # User features
    features['user_total_orders'] = user_data.get('user_total_orders', 0)
    features['user_avg_order_value'] = user_data.get('user_avg_order_value', 0)
    features['user_order_frequency_per_week'] = user_data.get('user_order_frequency_per_week', 0)
    features['user_offer_sensitivity'] = user_data.get('user_offer_sensitivity', 0.5)
    features.update(segment_features)
    
    # Restaurant features
    features['restaurant_rating'] = restaurant_data.get('restaurant_rating', 4.0)
    features['restaurant_is_chain'] = int(restaurant_data.get('restaurant_is_chain', False))
    features['restaurant_price_range'] = restaurant_data.get('restaurant_price_range', 'mid_range')
    features['restaurant_cuisine'] = restaurant_data.get('restaurant_cuisine', 'Indian')
    features['restaurant_avg_item_price'] = restaurant_data.get('restaurant_avg_item_price', 250)
    
    # Cart features
    features.update(cart_features)
    features.update(missing_categories)
    
    # Context features
    features['day_of_week'] = context.get('day_of_week', 0)
    features['is_weekend'] = int(context.get('is_weekend', False))
    features.update(time_features)
    
    # City/zone
    features['city'] = context.get('city', 'Delhi')
    features['delivery_zone'] = context.get('delivery_zone', 'zone_1')
    
    return features


def generate_candidate_items_for_cart(restaurant_items, cart_features, n_candidates=50):
    """Generate candidate items to rank for a given cart"""
    
    # Priority items based on what's missing in cart
    priorities = []
    
    if cart_features.get('cart_beverage_count', 0) == 0:
        priorities.append('beverage')
    if cart_features.get('cart_dessert_count', 0) == 0 and cart_features.get('cart_total_value', 0) > 250:
        priorities.append('dessert')
    if cart_features.get('cart_appetizer_count', 0) == 0:
        priorities.append('appetizer')
    if cart_features.get('cart_side_dish_count', 0) == 0:
        priorities.append('side_dish')
    
    candidates = []
    
    # Add priority items first
    for category in priorities:
        category_items = restaurant_items[restaurant_items['item_category'] == category]
        if len(category_items) > 0:
            sample = category_items.sample(min(10, len(category_items)))
            candidates.extend(sample.to_dict('records'))
    
    # Add other items
    other_items = restaurant_items[~restaurant_items['item_category'].isin(priorities)]
    if len(other_items) > 0:
        sample = other_items.sample(min(n_candidates - len(candidates), len(other_items)))
        candidates.extend(sample.to_dict('records'))
    
    return candidates[:n_candidates]

