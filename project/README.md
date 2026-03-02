# CSAO Rail Recommendation System

A real-time machine learning recommendation system for food delivery cart add-ons.

## Problem Statement

Build an intelligent recommendation system that suggests relevant add-on items to customers based on their current cart composition, contextual factors, and historical behavior patterns, while maintaining high acceptance rates and customer satisfaction.

## Key Features

- **Real-time predictions** (< 300ms latency)
- **Context-aware recommendations** (meal time, restaurant type, user segments)
- **Dynamic ranking** (updates as items are added to cart)
- **Scalable architecture** (handles millions of requests daily)
- **Comprehensive evaluation** (offline metrics + business impact)

## Project Structure

```
project/
├── config.py                 # Configuration settings
├── data_generator.py         # Synthetic data generation
├── feature_engineering.py    # Feature preprocessing
├── model.py                  # ML model (LightGBM)
├── train.py                  # Training pipeline
├── predict.py                # Real-time API service
├── evaluate.py               # Evaluation metrics
├── requirements.txt          # Dependencies
├── data/                     # Data files
├── models/                   # Trained models
└── output/                   # Evaluation results
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Training Data

```bash
python data_generator.py
```

Or generate data and train in one go:

```bash
python train.py --n-orders 30000
```

### 2. Train the Model

```bash
python train.py --n-orders 30000 --n-users 5000 --n-restaurants 300
```

### 3. Run the API Service

```bash
python predict.py
```

The API will start at `http://localhost:8000`

### 4. Get Recommendations

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "cart_items": [
      {"item_id": 1, "item_name": "Chicken Biryani", "item_category": "main_dish", "item_price": 250, "item_is_veg": false}
    ],
    "user": {
      "user_id": 123,
      "user_total_orders": 50,
      "user_avg_order_value": 350,
      "user_segment": "regular",
      "user_order_frequency_per_week": 3,
      "user_offer_sensitivity": 0.5
    },
    "restaurant": {
      "restaurant_id": 1,
      "restaurant_cuisine": "Indian",
      "restaurant_price_range": "mid_range",
      "restaurant_rating": 4.5,
      "restaurant_is_chain": false,
      "restaurant_avg_item_price": 250
    },
    "context": {
      "hour": 19,
      "day_of_week": 5,
      "is_weekend": true,
      "meal_time": "dinner",
      "city": "Delhi"
    },
    "n_recommendations": 8
  }'
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Detailed health status |
| `/recommend` | POST | Get recommendations |
| `/batch_recommend` | POST | Batch recommendations |

## Model Performance

### Evaluation Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| AUC-ROC | > 0.75 | Overall model discrimination |
| Precision@K | > 0.15 | Accuracy of top-K recommendations |
| Recall@K | > 0.20 | Coverage of relevant items |
| NDCG | > 0.25 | Ranking quality |

### Business Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Acceptance Rate | > 12% | Recommended items added to cart |
| AOV Lift | > 5% | Increase in average order value |
| CTR | > 8% | User engagement with recommendations |
| Latency | < 300ms | Inference time |

## Feature Engineering

### User Features
- Historical ordering behavior (frequency, recency, monetary)
- Preferred delivery zones, restaurants, cuisine types
- User segment (budget, premium, regular, occasional)
- Offer sensitivity

### Restaurant Features
- Cuisine type, price range, ratings
- Delivery time, order volume
- Chain vs. independent indicator

### Cart Features
- Current items (categories, prices, quantities)
- Cart-level aggregates (total value, item count)
- Missing meal components

### Contextual Features
- Time of day (breakfast, lunch, dinner, late-night)
- Day of week, weekend indicator
- City and delivery zone

### Compatibility Features
- Item-to-cart price ratio
- Category completeness score
- Meal time relevance

## Model Architecture

- **Algorithm**: LightGBM (Gradient Boosting)
- **Training**: K-Fold cross-validation (k=3)
- **Early stopping**: 50 rounds
- **Features**: ~50 engineered features

## Scaling Considerations

1. **Latency Optimization**
   - Feature caching (300s TTL)
   - Batch predictions for multiple items
   - Model quantization for inference

2. **Data Freshness**
   - Daily model retraining
   - Hourly feature updates
   - Real-time user behavior signals

3. **Cold Start**
   - Popularity-based fallback
   - Collaborative filtering hybrid
   - Restaurant-specific recommendations

## Evaluation Framework

### Offline Evaluation
- Temporal train-test split
- Metrics: AUC, Precision@K, Recall@K, NDCG
- Segment-level analysis

### Online A/B Testing
- Compare against baseline
- Track business metrics
- Monitor user experience

## Example Use Cases

1. **Biryani Order** → Recommend Salan → Added → Recommend Gulab Jamun → Added → Recommend Drinks
2. **Pizza Order** → Recommend Beverages → Added → Recommend Desserts
3. **Large Order** → Recommend Extra Utensils/Sauces

## License

MIT License

