"""
Synthetic Data Generator for CSAO Rail Recommendation System
Generates realistic training data based on the problem statement requirements
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import json
from config import (
    USER_SEGMENTS, CUISINE_TYPES, PRICE_RANGES, MEAL_TIMES,
    ITEM_CATEGORIES, NUM_RECOMMENDATIONS
)

np.random.seed(42)
random.seed(42)


class DataGenerator:
    """Generate synthetic data for training the recommendation model"""
    
    def __init__(self, n_users=10000, n_restaurants=1000, n_items=5000):
        self.n_users = n_users
        self.n_restaurants = n_restaurants
        self.n_items = n_items
        self.users = None
        self.restaurants = None
        self.items = None
        self.orders = None
        
    def generate_users(self):
        """Generate user profiles with historical behavior"""
        users = []
        for user_id in range(self.n_users):
            segment = random.choice(USER_SEGMENTS)
            if segment == 'budget':
                avg_aov = np.random.lognormal(4.5, 0.3)  # ~150
                order_freq = np.random.randint(1, 4)
            elif segment == 'premium':
                avg_aov = np.random.lognormal(5.5, 0.4)  # ~400
                order_freq = np.random.randint(2, 6)
            elif segment == 'regular':
                avg_aov = np.random.lognormal(5.0, 0.35)  # ~250
                order_freq = np.random.randint(2, 5)
            else:  # occasional
                avg_aov = np.random.lognormal(4.8, 0.4)
                order_freq = np.random.randint(1, 2)
                
            user = {
                'user_id': user_id,
                'user_segment': segment,
                'user_avg_order_value': round(avg_aov, 2),
                'user_total_orders': int(np.random.exponential(20) + 5),
                'user_order_frequency_per_week': order_freq,
                'user_last_order_days_ago': int(np.random.exponential(10) + 1),
                'user_preferred_cuisine': random.choice(CUISINE_TYPES),
                'user_delivery_zone': f"zone_{random.randint(1, 50)}",
                'user_offer_sensitivity': np.random.beta(2, 5) if segment == 'budget' else np.random.beta(3, 7),
                'user_avg_distance_km': round(np.random.uniform(1, 10), 1)
            }
            users.append(user)
        
        self.users = pd.DataFrame(users)
        return self.users
    
    def generate_restaurants(self):
        """Generate restaurant profiles"""
        restaurants = []
        for restaurant_id in range(self.n_restaurants):
            cuisine = random.choice(CUISINE_TYPES)
            price_range = random.choice(PRICE_RANGES)
            
            if price_range == 'budget':
                avg_item_price = round(np.random.uniform(80, 200), 2)
            elif price_range == 'premium':
                avg_item_price = round(np.random.uniform(300, 800), 2)
            else:
                avg_item_price = round(np.random.uniform(150, 400), 2)
            
            restaurant = {
                'restaurant_id': restaurant_id,
                'restaurant_cuisine': cuisine,
                'restaurant_price_range': price_range,
                'restaurant_rating': round(np.random.normal(4.0, 0.5).clip(3.0, 5.0), 1),
                'restaurant_delivery_time_min': int(np.random.normal(35, 10).clip(15, 75)),
                'restaurant_order_volume': int(np.random.exponential(500) + 100),
                'restaurant_is_chain': random.random() < 0.3,
                'restaurant_category': random.choice(['delivery', 'dine-in', 'cloud_kitchen']),
                'restaurant_avg_item_price': avg_item_price,
                'restaurant_num_items': int(np.random.randint(30, 150))
            }
            restaurants.append(restaurant)
        
        self.restaurants = pd.DataFrame(restaurants)
        return self.restaurants
    
    def generate_items(self):
        """Generate menu items"""
        items = []
        item_id = 0
        
        cuisine_item_mapping = {
            'Indian': ['Biryani', 'Curry', 'Naan', 'Pulav', 'Kebab', 'Dal', 'Paneer'],
            'Chinese': ['Fried Rice', 'Noodles', 'Manchurian', 'Dim Sum', 'Soup'],
            'Italian': ['Pizza', 'Pasta', 'Lasagna', 'Risotto', 'Garlic Bread'],
            'Mexican': ['Tacos', 'Burrito', 'Quesadilla', 'Nachos', 'Enchilada'],
            'American': ['Burger', 'Fries', 'Hot Dog', 'Sandwich', 'Steak'],
            'Thai': ['Pad Thai', 'Green Curry', 'Tom Yum', 'Spring Roll'],
            'Japanese': ['Sushi', 'Ramen', 'Tempura', 'Miso Soup', 'Udon'],
            'Mediterranean': ['Hummus', 'Falafel', 'Shawarma', 'Greek Salad'],
            'Fast Food': ['Fries', 'Chicken Wings', 'Pizza', 'Burger'],
            'Bakery': ['Croissant', 'Muffin', 'Cake', 'Cookie', 'Bread']
        }
        
        # Category-specific items
        category_items = {
            'main_dish': ['Rice', 'Biryani', 'Curry', 'Pizza', 'Pasta', 'Burger', 'Bowl'],
            'beverage': ['Soft Drink', 'Water', 'Lassi', 'Juice', 'Smoothie', 'Tea', 'Coffee'],
            'dessert': ['Ice Cream', 'Cake', 'Gulab Jamun', 'Rasgulla', 'Brownie', 'Pastry'],
            'appetizer': ['Fries', 'Soup', 'Salad', 'Spring Roll', 'Pakora', 'Nachos'],
            'side_dish': ['Raita', 'Salan', 'Pickle', 'Chutney', 'Bread', 'Extra'],
            'combo': ['Meal Combo', 'Value Meal', 'Family Pack', 'Single Meal']
        }
        
        for restaurant_id in range(self.n_restaurants):
            restaurant = self.restaurants.iloc[restaurant_id]
            cuisine = restaurant['restaurant_cuisine']
            n_items_restaurant = restaurant['restaurant_num_items']
            
            for _ in range(n_items_restaurant):
                category = random.choices(
                    ITEM_CATEGORIES, 
                    weights=[0.5, 0.15, 0.1, 0.1, 0.1, 0.05]
                )[0]
                
                base_items = category_items[category]
                if cuisine in cuisine_item_mapping:
                    base_items = cuisine_item_mapping[cuisine][:3] + base_items
                
                item_name = f"{random.choice(base_items)} {random.choice(['Special', 'Classic', 'Premium', 'Regular', '']).strip()}"
                
                is_veg = random.random() < 0.6 if category != 'beverage' else random.random() < 0.8
                
                base_price = restaurant['restaurant_avg_item_price']
                if category == 'beverage':
                    price = round(base_price * random.uniform(0.15, 0.35), 0)
                elif category == 'dessert':
                    price = round(base_price * random.uniform(0.25, 0.5), 0)
                elif category == 'appetizer':
                    price = round(base_price * random.uniform(0.3, 0.6), 0)
                elif category == 'side_dish':
                    price = round(base_price * random.uniform(0.2, 0.4), 0)
                else:  # main_dish or combo
                    price = round(base_price * random.uniform(0.8, 1.5), 0)
                
                item = {
                    'item_id': item_id,
                    'restaurant_id': restaurant_id,
                    'item_name': item_name,
                    'item_category': category,
                    'item_price': max(30, price),
                    'item_is_veg': is_veg,
                    'item_cuisine': cuisine,
                    'item_popularity_score': round(np.random.uniform(0.1, 1.0), 2),
                    'item_margin': round(np.random.uniform(0.2, 0.5), 2)
                }
                items.append(item)
                item_id += 1
        
        self.items = pd.DataFrame(items)
        return self.items
    
    def generate_orders(self, n_orders=100000):
        """Generate order data with cart interactions"""
        orders = []
        
        for order_id in range(n_orders):
            # Select random user and restaurant
            user = self.users.sample(1).iloc[0]
            restaurant = self.restaurants.sample(1).iloc[0]
            
            # Generate temporal context
            order_date = datetime.now() - timedelta(days=random.randint(1, 90))
            hour = random.choices(
                range(24),
                weights=[0.5, 0.3, 0.3, 0.5, 1, 2, 3, 4, 5, 5, 6, 7, 8, 6, 5, 5, 6, 8, 10, 12, 10, 5, 2, 1]
            )[0]
            
            # Determine meal time
            meal_time = 'late_night'
            for mt, (start, end) in MEAL_TIMES.items():
                if start <= hour < end or (start > end and (hour >= start or hour < end)):
                    meal_time = mt
                    break
            
            # Generate cart items (main dishes first, then add-ons)
            cart_items = []
            n_main_dishes = random.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
            
            # Get available items for restaurant
            restaurant_items = self.items[self.items['restaurant_id'] == restaurant['restaurant_id']]
            
            # Add main dishes
            main_dishes = restaurant_items[restaurant_items['item_category'] == 'main_dish'].sample(
                min(n_main_dishes, len(restaurant_items[restaurant_items['item_category'] == 'main_dish']))
            )
            if len(main_dishes) == 0:
                main_dishes = restaurant_items.sample(min(n_main_dishes, len(restaurant_items)))
            
            for _, item in main_dishes.iterrows():
                cart_items.append({
                    'item_id': item['item_id'],
                    'item_category': item['item_category'],
                    'item_price': item['item_price'],
                    'item_is_veg': item['item_is_veg']
                })
            
            # Simulate add-on decisions (what user actually adds)
            cart_value = sum(item['item_price'] for item in cart_items)
            add_ons_added = []
            
            # Beverage recommendation logic
            if random.random() < 0.4:
                candidate_beverages = restaurant_items[
                    (restaurant_items['item_category'] == 'beverage') & 
                    (restaurant_items['item_price'] <= cart_value * 0.4)
                ]
                if len(candidate_beverages) > 0:
                    beverage = candidate_beverages.sample(1).iloc[0]
                    add_ons_added.append({
                        'item_id': beverage['item_id'],
                        'item_category': beverage['item_category'],
                        'item_price': beverage['item_price'],
                        'item_is_veg': beverage['item_is_veg'],
                        'is_recommended': random.random() < 0.7,
                        'was_clicked': random.random() < 0.5
                    })
            
            # Side dish recommendation (if main dish is Indian)
            if restaurant['restaurant_cuisine'] == 'Indian' and random.random() < 0.5:
                candidate_sides = restaurant_items[restaurant_items['item_category'] == 'side_dish']
                if len(candidate_sides) > 0:
                    side = candidate_sides.sample(1).iloc[0]
                    add_ons_added.append({
                        'item_id': side['item_id'],
                        'item_category': side['item_category'],
                        'item_price': side['item_price'],
                        'item_is_veg': side['item_is_veg'],
                        'is_recommended': random.random() < 0.6,
                        'was_clicked': random.random() < 0.4
                    })
            
            # Dessert recommendation (for higher cart values)
            if cart_value > 300 and random.random() < 0.35:
                candidate_desserts = restaurant_items[restaurant_items['item_category'] == 'dessert']
                if len(candidate_desserts) > 0:
                    dessert = candidate_desserts.sample(1).iloc[0]
                    add_ons_added.append({
                        'item_id': dessert['item_id'],
                        'item_category': dessert['item_category'],
                        'item_price': dessert['item_price'],
                        'item_is_veg': dessert['item_is_veg'],
                        'is_recommended': random.random() < 0.5,
                        'was_clicked': random.random() < 0.3
                    })
            
            # Build order record
            order = {
                'order_id': order_id,
                'user_id': user['user_id'],
                'restaurant_id': restaurant['restaurant_id'],
                'order_datetime': order_date,
                'hour_of_day': hour,
                'day_of_week': order_date.weekday(),
                'is_weekend': order_date.weekday() >= 5,
                'meal_time': meal_time,
                'city': random.choice(['Delhi', 'Mumbai', 'Bangalore', 'Chennai', 'Kolkata']),
                'delivery_zone': user['user_delivery_zone'],
                'cart_items': json.dumps(cart_items),
                'add_ons_added': json.dumps(add_ons_added),
                'cart_total_value': cart_value + sum(a['item_price'] for a in add_ons_added),
                'cart_item_count': len(cart_items) + len(add_ons_added),
                'user_segment': user['user_segment'],
                'user_avg_order_value': user['user_avg_order_value'],
                'user_total_orders': user['user_total_orders'],
                'user_order_frequency_per_week': user['user_order_frequency_per_week'],
                'user_offer_sensitivity': user['user_offer_sensitivity'],
                'restaurant_cuisine': restaurant['restaurant_cuisine'],
                'restaurant_price_range': restaurant['restaurant_price_range'],
                'restaurant_rating': restaurant['restaurant_rating'],
                'restaurant_is_chain': restaurant['restaurant_is_chain']
            }
            orders.append(order)
        
        self.orders = pd.DataFrame(orders)
        return self.orders
    
    def generate_training_data(self, n_orders=100000):
        """Generate training data with positive/negative samples for recommendations"""
        print("Generating users...")
        self.generate_users()
        
        print("Generating restaurants...")
        self.generate_restaurants()
        
        print("Generating items...")
        self.generate_items()
        
        print("Generating orders...")
        self.generate_orders(n_orders)
        
        # Generate recommendation samples
        print("Generating recommendation samples...")
        training_data = self._generate_recommendation_samples()
        
        return training_data
    
    def _generate_recommendation_samples(self):
        """Create positive and negative samples for each cart context"""
        samples = []
        
        for _, order in self.orders.iterrows():
            cart_items = json.loads(order['cart_items'])
            add_ons_added = json.loads(order['add_ons_added'])
            
            # Get restaurant items
            restaurant_items = self.items[self.items['restaurant_id'] == order['restaurant_id']]
            
            # Get user's past order history
            user_orders = self.orders[self.orders['user_id'] == order['user_id']]
            
            # Create cart features
            cart_features = self._extract_cart_features(cart_items)
            
            # Get items in cart by category
            cart_categories = set(item['item_category'] for item in cart_items)
            
            # Generate positive samples (items that were added)
            added_item_ids = set(a['item_id'] for a in add_ons_added)
            
            for add_on in add_ons_added:
                item = self.items[self.items['item_id'] == add_on['item_id']].iloc[0]
                sample = self._create_sample(
                    order, cart_features, item, 1,
                    restaurant_items, user_orders, add_on
                )
                samples.append(sample)
            
            # Generate negative samples (recommended but not added)
            recommended_not_added = 0
            candidate_items = restaurant_items[
                (restaurant_items['item_category'].isin(['beverage', 'dessert', 'appetizer', 'side_dish'])) &
                (~restaurant_items['item_id'].isin(added_item_ids))
            ].sample(min(20, len(restaurant_items)))
            
            for _, item in candidate_items.iterrows():
                if recommended_not_added >= 3:  # Limit negative samples
                    break
                if item['item_id'] not in added_item_ids:
                    sample = self._create_sample(
                        order, cart_features, item, 0,
                        restaurant_items, user_orders
                    )
                    samples.append(sample)
                    recommended_not_added += 1
        
        return pd.DataFrame(samples)
    
    def _extract_cart_features(self, cart_items):
        """Extract features from cart items"""
        if not cart_items:
            return {
                'cart_total_value': 0,
                'cart_item_count': 0,
                'cart_main_dish_count': 0,
                'cart_beverage_count': 0,
                'cart_dessert_count': 0,
                'cart_appetizer_count': 0,
                'cart_veg_item_count': 0,
                'cart_non_veg_item_count': 0,
                'cart_avg_item_price': 0,
                'cart_max_item_price': 0
            }
        
        prices = [item['item_price'] for item in cart_items]
        return {
            'cart_total_value': sum(prices),
            'cart_item_count': len(cart_items),
            'cart_main_dish_count': sum(1 for item in cart_items if item['item_category'] == 'main_dish'),
            'cart_beverage_count': sum(1 for item in cart_items if item['item_category'] == 'beverage'),
            'cart_dessert_count': sum(1 for item in cart_items if item['item_category'] == 'dessert'),
            'cart_appetizer_count': sum(1 for item in cart_items if item['item_category'] == 'appetizer'),
            'cart_veg_item_count': sum(1 for item in cart_items if item.get('item_is_veg', True)),
            'cart_non_veg_item_count': sum(1 for item in cart_items if not item.get('item_is_veg', False)),
            'cart_avg_item_price': np.mean(prices),
            'cart_max_item_price': max(prices)
        }
    
    def _create_sample(self, order, cart_features, item, label, restaurant_items, user_orders, add_on_info=None):
        """Create a single training sample"""
        # User features
        user = self.users[self.users['user_id'] == order['user_id']].iloc[0]
        
        # Item features
        item_user_history = user_orders[user_orders['restaurant_id'] == order['restaurant_id']]
        
        # Contextual compatibility score
        compatibility_score = self._calculate_compatibility(
            item, order, cart_features, restaurant_items
        )
        
        sample = {
            # Target
            'label': label,
            
            # User features
            'user_total_orders': order['user_total_orders'],
            'user_avg_order_value': order['user_avg_order_value'],
            'user_order_frequency_per_week': order['user_order_frequency_per_week'],
            'user_offer_sensitivity': order['user_offer_sensitivity'],
            'user_segment_budget': 1 if order['user_segment'] == 'budget' else 0,
            'user_segment_premium': 1 if order['user_segment'] == 'premium' else 0,
            'user_segment_regular': 1 if order['user_segment'] == 'regular' else 0,
            'user_order_history_count': len(item_user_history),
            'user_same_restaurant_orders': len(user_orders[user_orders['restaurant_id'] == order['restaurant_id']]),
            
            # Restaurant features
            'restaurant_rating': order['restaurant_rating'],
            'restaurant_is_chain': int(order['restaurant_is_chain']),
            'restaurant_price_budget': 1 if order['restaurant_price_range'] == 'budget' else 0,
            'restaurant_price_premium': 1 if order['restaurant_price_range'] == 'premium' else 0,
            
            # Cart features
            'cart_total_value': cart_features['cart_total_value'],
            'cart_item_count': cart_features['cart_item_count'],
            'cart_main_dish_count': cart_features['cart_main_dish_count'],
            'cart_beverage_count': cart_features['cart_beverage_count'],
            'cart_dessert_count': cart_features['cart_dessert_count'],
            'cart_appetizer_count': cart_features['cart_appetizer_count'],
            'cart_veg_item_count': cart_features['cart_veg_item_count'],
            'cart_non_veg_item_count': cart_features['cart_non_veg_item_count'],
            'cart_avg_item_price': cart_features['cart_avg_item_price'],
            'cart_max_item_price': cart_features['cart_max_item_price'],
            
            # Context features
            'hour_of_day': order['hour_of_day'],
            'day_of_week': order['day_of_week'],
            'is_weekend': int(order['is_weekend']),
            'meal_time_breakfast': 1 if order['meal_time'] == 'breakfast' else 0,
            'meal_time_lunch': 1 if order['meal_time'] == 'lunch' else 0,
            'meal_time_dinner': 1 if order['meal_time'] == 'dinner' else 0,
            'meal_time_late_night': 1 if order['meal_time'] == 'late_night' else 0,
            
            # Item features
            'item_price': item['item_price'],
            'item_is_veg': int(item['item_is_veg']),
            'item_popularity_score': item['item_popularity_score'],
            'item_margin': item['item_margin'],
            'item_category_beverage': 1 if item['item_category'] == 'beverage' else 0,
            'item_category_dessert': 1 if item['item_category'] == 'dessert' else 0,
            'item_category_appetizer': 1 if item['item_category'] == 'appetizer' else 0,
            'item_category_side_dish': 1 if item['item_category'] == 'side_dish' else 0,
            
            # Compatibility features
            'item_price_to_cart_ratio': item['item_price'] / max(cart_features['cart_total_value'], 1),
            'compatibility_score': compatibility_score,
            'cart_missing_beverage': 1 if cart_features['cart_beverage_count'] == 0 and item['item_category'] == 'beverage' else 0,
            'cart_missing_dessert': 1 if cart_features['cart_dessert_count'] == 0 and item['item_category'] == 'dessert' else 0,
            'cart_missing_appetizer': 1 if cart_features['cart_appetizer_count'] == 0 and item['item_category'] == 'appetizer' else 0,
            'meal_time_match_beverage': 1 if (order['meal_time'] in ['lunch', 'dinner'] and item['item_category'] == 'beverage') else 0,
            'meal_time_match_dessert': 1 if (order['meal_time'] == 'dinner' and item['item_category'] == 'dessert') else 0,
            
            # IDs for reference
            'order_id': order['order_id'],
            'user_id': order['user_id'],
            'restaurant_id': order['restaurant_id'],
            'item_id': item['item_id']
        }
        
        return sample
    
    def _calculate_compatibility(self, item, order, cart_features, restaurant_items):
        """Calculate compatibility score between item and cart context"""
        score = 0.5
        
        # Price compatibility
        if cart_features['cart_total_value'] > 0:
            price_ratio = item['item_price'] / cart_features['cart_total_value']
            if 0.1 <= price_ratio <= 0.5:
                score += 0.2
            elif price_ratio > 0.5:
                score -= 0.1
        
        # Category completeness
        if item['item_category'] == 'beverage' and cart_features['cart_beverage_count'] == 0:
            score += 0.2
        if item['item_category'] == 'dessert' and cart_features['cart_dessert_count'] == 0 and cart_features['cart_total_value'] > 300:
            score += 0.15
        
        # Meal time relevance
        if order['meal_time'] in ['lunch', 'dinner']:
            if item['item_category'] == 'beverage':
                score += 0.1
            if item['item_category'] == 'dessert' and order['meal_time'] == 'dinner':
                score += 0.1
        
        # Cuisine matching
        if item['item_cuisine'] == order['restaurant_cuisine']:
            score += 0.1
        
        return round(score, 2)


def generate_and_save_data(output_path='data'):
    """Generate and save all data files"""
    import os
    os.makedirs(output_path, exist_ok=True)
    
    generator = DataGenerator(n_users=10000, n_restaurants=500, n_items=15000)
    
    print("Starting data generation...")
    training_data = generator.generate_training_data(n_orders=50000)
    
    # Save data
    print(f"Saving training data ({len(training_data)} samples)...")
    training_data.to_csv(f'{output_path}/training_data.csv', index=False)
    
    print(f"Saving users ({len(generator.users)} users)...")
    generator.users.to_csv(f'{output_path}/users.csv', index=False)
    
    print(f"Saving restaurants ({len(generator.restaurants)} restaurants)...")
    generator.restaurants.to_csv(f'{output_path}/restaurants.csv', index=False)
    
    print(f"Saving items ({len(generator.items)} items)...")
    generator.items.to_csv(f'{output_path}/items.csv', index=False)
    
    print("Data generation complete!")
    
    return generator, training_data


if __name__ == '__main__':
    generate_and_save_data()

