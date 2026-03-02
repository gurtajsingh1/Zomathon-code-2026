"""
Configuration settings for CSAO Rail Recommendation System
"""

import os

# ==================== PATHS ====================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

# ==================== MODEL CONFIG ====================
MODEL_PARAMS = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': 63,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'max_depth': 8,
    'min_child_samples': 50,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'n_estimators': 500,
    'random_state': 42,
    'verbose': -1
}

# ==================== RECOMMENDATION CONFIG ====================
NUM_RECOMMENDATIONS = 10  # Number of items to recommend
TOP_K_METRICS = [3, 5, 8, 10]  # K values for precision@K, recall@K

# ==================== LATENCY TARGETS ====================
MAX_LATENCY_MS = 300  # Maximum inference latency in milliseconds
FEATURE_CACHE_TTL_SECONDS = 300  # Cache TTL for features

# ==================== FEATURE CONFIG ====================
USER_FEATURES = [
    'user_total_orders',
    'user_avg_order_value',
    'user_last_order_days_ago',
    'user_preferred_cuisine',
    'user_segment',  # budget, premium, occasional
    'user_delivery_zone',
    'user_offer_sensitivity',
    'user_order_frequency_per_week'
]

RESTAURANT_FEATURES = [
    'restaurant_cuisine',
    'restaurant_price_range',
    'restaurant_rating',
    'restaurant_delivery_time_min',
    'restaurant_order_volume',
    'restaurant_is_chain',
    'restaurant_category'
]

CART_FEATURES = [
    'cart_total_value',
    'cart_item_count',
    'cart_main_dish_count',
    'cart_beverage_count',
    'cart_dessert_count',
    'cart_appetizer_count',
    'cart_veg_item_count',
    'cart_non_veg_item_count',
    'cart_avg_item_price',
    'cart_max_item_price'
]

CONTEXT_FEATURES = [
    'hour_of_day',
    'day_of_week',
    'is_weekend',
    'meal_time',  # breakfast, lunch, dinner, late_night
    'city',
    'delivery_zone'
]

# ==================== ITEM CATEGORIES ====================
ITEM_CATEGORIES = ['main_dish', 'beverage', 'dessert', 'appetizer', 'side_dish', 'combo']

# ==================== MEAL TIMES ====================
MEAL_TIMES = {
    'breakfast': (6, 11),
    'lunch': (11, 15),
    'dinner': (18, 22),
    'late_night': (22, 6)
}

# ==================== USER SEGMENTS ====================
USER_SEGMENTS = ['budget', 'regular', 'premium', 'occasional']

# ==================== CUISINE TYPES ====================
CUISINE_TYPES = [
    'Indian', 'Chinese', 'Italian', 'Mexican', 'American',
    'Thai', 'Japanese', 'Mediterranean', 'Fast Food', 'Bakery'
]

# ==================== PRICE RANGES ====================
PRICE_RANGES = ['budget', 'mid_range', 'premium']

# ==================== DATA SPLIT ====================
TRAIN_TEST_SPLIT = 0.8
RANDOM_SEED = 42

# ==================== BUSINESS METRICS TARGETS ====================
TARGET_AUC = 0.75
TARGET_PRECISION_AT_5 = 0.15
TARGET_RECALL_AT_5 = 0.20
TARGET_NDCG = 0.25

# Target business metrics
TARGET_ACCEPTANCE_RATE = 0.12  # 12% of recommended items added
TARGET_AOV_LIFT = 0.05  # 5% increase in AOV
TARGET_CTR = 0.08  # 8% click-through rate

