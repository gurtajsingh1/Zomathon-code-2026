"""
Real-time Prediction Service for CSAO Rail Recommendation System
FastAPI-based API for serving recommendations
"""

import time
import json
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

# Import project modules
from config import NUM_RECOMMENDATIONS, MAX_LATENCY_MS
from model import RecommendationModel, RankingModel
from feature_engineering import (
    CartFeatureExtractor, 
    ContextFeatureExtractor,
    generate_candidate_items_for_cart,
    prepare_features_for_inference
)


# ==================== DATA MODELS ====================

class CartItem(BaseModel):
    """Cart item model"""
    item_id: int
    item_name: Optional[str] = None
    item_category: str
    item_price: float
    item_is_veg: bool = True
    item_cuisine: Optional[str] = None
    item_popularity_score: Optional[float] = 0.5
    item_margin: Optional[float] = 0.3


class UserData(BaseModel):
    """User data model"""
    user_id: int
    user_total_orders: int = 0
    user_avg_order_value: float = 0
    user_last_order_days_ago: int = 0
    user_order_frequency_per_week: float = 0
    user_preferred_cuisine: Optional[str] = None
    user_segment: str = "regular"
    user_delivery_zone: Optional[str] = None
    user_offer_sensitivity: float = 0.5


class RestaurantData(BaseModel):
    """Restaurant data model"""
    restaurant_id: int
    restaurant_cuisine: str
    restaurant_price_range: str = "mid_range"
    restaurant_rating: float = 4.0
    restaurant_delivery_time_min: int = 35
    restaurant_order_volume: int = 0
    restaurant_is_chain: bool = False
    restaurant_category: Optional[str] = None
    restaurant_avg_item_price: float = 250


class ContextData(BaseModel):
    """Context data model"""
    hour: int = Field(default=12, ge=0, le=23)
    day_of_week: int = Field(default=0, ge=0, le=6)
    is_weekend: bool = False
    meal_time: Optional[str] = None
    city: str = "Delhi"
    delivery_zone: Optional[str] = None


class RecommendationRequest(BaseModel):
    """Request model for recommendations"""
    cart_items: List[CartItem]
    user: UserData
    restaurant: RestaurantData
    context: ContextData
    n_recommendations: int = Field(default=NUM_RECOMMENDATIONS, le=20)


class RecommendedItem(BaseModel):
    """Recommended item model"""
    item_id: int
    item_name: str
    item_category: str
    item_price: float
    item_is_veg: bool
    score: float
    reasoning: Optional[str] = None


class RecommendationResponse(BaseModel):
    """Response model for recommendations"""
    recommendations: List[RecommendedItem]
    request_id: str
    inference_time_ms: float
    cart_value: float
    cart_items_count: int


# ==================== PREDICTION SERVICE ====================

class RecommendationService:
    """Service for generating recommendations"""
    
    def __init__(self, model_path: str = 'models/recommendation_model.pkl'):
        self.model = None
        self.ranker = RankingModel()
        self.items_df = None
        self.load_model(model_path)
        
    def load_model(self, model_path: str):
        """Load the trained model"""
        try:
            self.model = RecommendationModel.load(model_path)
            print(f"Model loaded from {model_path}")
        except FileNotFoundError:
            print(f"Warning: Model not found at {model_path}")
            print("Please train the model first using train.py")
            self.model = None
    
    def load_items(self, items_path: str = 'data/items.csv'):
        """Load items data"""
        try:
            self.items_df = pd.read_csv(items_path)
            print(f"Loaded {len(self.items_df)} items")
        except FileNotFoundError:
            print(f"Warning: Items data not found at {items_path}")
            self.items_df = None
    
    def get_recommendations(
        self,
        cart_items: List[CartItem],
        user: UserData,
        restaurant: RestaurantData,
        context: ContextData,
        n_recommendations: int = NUM_RECOMMENDATIONS
    ) -> RecommendationResponse:
        """Generate recommendations for the given cart"""
        
        start_time = time.time()
        
        # Convert cart items to dict list
        cart_items_dict = [item.dict() for item in cart_items]
        
        # Extract cart features
        cart_features = CartFeatureExtractor.extract_cart_features(cart_items_dict)
        
        # Determine meal time if not provided
        meal_time = context.meal_time
        if not meal_time:
            time_features = ContextFeatureExtractor.extract_time_features(context.hour)
            meal_time = time_features['meal_time']
        
        # Prepare context dict
        context_dict = {
            'hour': context.hour,
            'day_of_week': context.day_of_week,
            'is_weekend': context.is_weekend,
            'meal_time': meal_time,
            'city': context.city,
            'delivery_zone': context.delivery_zone,
            'restaurant_cuisine': restaurant.restaurant_cuisine
        }
        
        # Prepare user features
        user_dict = user.dict()
        
        # Prepare restaurant features
        restaurant_dict = restaurant.dict()
        
        # Get candidate items from restaurant
        if self.items_df is not None:
            restaurant_items = self.items_df[
                self.items_df['restaurant_id'] == restaurant.restaurant_id
            ]
            if len(restaurant_items) == 0:
                restaurant_items = self.items_df
        else:
            # Use cart items as fallback
            restaurant_items = pd.DataFrame(cart_items_dict)
        
        # Generate candidate items
        candidates = generate_candidate_items_for_cart(
            restaurant_items, cart_features, n_candidates=50
        )
        
        # Calculate compatibility scores
        candidates = CartFeatureExtractor.calculate_compatibility_scores(
            candidates, cart_features, context_dict
        )
        
        # If model is not loaded, use heuristic-based ranking
        if self.model is None:
            recommendations = self._heuristic_ranking(
                candidates, cart_features, context_dict, n_recommendations
            )
        else:
            # Use ML model for ranking
            recommendations = self.ranker.rank_items(
                cart_features, candidates, user_dict,
                restaurant_dict, context_dict, self.model,
                top_n=n_recommendations
            )
        
        # Convert to response format
        rec_items = []
        for item in recommendations:
            reasoning = self._generate_reasoning(item, cart_features, context_dict)
            rec_items.append(RecommendedItem(
                item_id=item.get('item_id', 0),
                item_name=item.get('item_name', 'Unknown Item'),
                item_category=item.get('item_category', 'main_dish'),
                item_price=item.get('item_price', 0),
                item_is_veg=item.get('item_is_veg', True),
                score=float(item.get('score', 0)),
                reasoning=reasoning
            ))
        
        # Calculate inference time
        inference_time = (time.time() - start_time) * 1000
        
        return RecommendationResponse(
            recommendations=rec_items,
            request_id=f"req_{int(time.time() * 1000)}",
            inference_time_ms=round(inference_time, 2),
            cart_value=cart_features['cart_total_value'],
            cart_items_count=cart_features['cart_item_count']
        )
    
    def _heuristic_ranking(
        self,
        candidates: List[Dict],
        cart_features: Dict,
        context: Dict,
        n_recommendations: int
    ) -> List[Dict]:
        """Fallback heuristic ranking when model is not available"""
        
        for item in candidates:
            score = item.get('compatibility_score', 0.5)
            
            # Boost score based on cart needs
            if item['item_category'] == 'beverage' and cart_features.get('cart_beverage_count', 0) == 0:
                score += 0.3
            if item['item_category'] == 'dessert' and cart_features.get('cart_dessert_count', 0) == 0:
                if cart_features.get('cart_total_value', 0) > 250:
                    score += 0.25
            if item['item_category'] == 'appetizer' and cart_features.get('cart_appetizer_count', 0) == 0:
                score += 0.2
            
            # Price reasonability
            price_ratio = item.get('item_price', 0) / max(cart_features.get('cart_total_value', 1), 1)
            if 0.15 <= price_ratio <= 0.4:
                score += 0.15
            
            # Meal time matching
            meal_time = context.get('meal_time', 'lunch')
            if item['item_category'] == 'beverage' and meal_time in ['lunch', 'dinner']:
                score += 0.1
            
            item['score'] = score
        
        # Sort by score
        candidates.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        return candidates[:n_recommendations]
    
    def _generate_reasoning(self, item: Dict, cart_features: Dict, context: Dict) -> str:
        """Generate human-readable reasoning for recommendation"""
        
        reasons = []
        
        category = item.get('item_category', '')
        
        # Cart completeness
        if category == 'beverage' and cart_features.get('cart_beverage_count', 0) == 0:
            reasons.append("Complete your meal with a refreshing beverage")
        elif category == 'dessert' and cart_features.get('cart_dessert_count', 0) == 0:
            if cart_features.get('cart_total_value', 0) > 300:
                reasons.append("Perfect time for a sweet treat!")
        elif category == 'appetizer' and cart_features.get('cart_appetizer_count', 0) == 0:
            reasons.append("Start your meal with an appetizer")
        
        # Price
        price_ratio = item.get('item_price', 0) / max(cart_features.get('cart_total_value', 1), 1)
        if price_ratio <= 0.25:
            reasons.append("Great value add-on")
        
        # Popularity
        if item.get('item_popularity_score', 0) > 0.7:
            reasons.append("Customer favorite")
        
        # Meal time
        meal_time = context.get('meal_time', '')
        if category == 'beverage' and meal_time in ['lunch', 'dinner']:
            reasons.append("Perfect for this meal time")
        
        return " | ".join(reasons) if reasons else "Recommended for you"


# ==================== FASTAPI APP ====================

app = FastAPI(
    title="CSAO Rail Recommendation API",
    description="Real-time recommendation system for cart add-ons",
    version="1.0.0"
)

# Initialize service
service = None


@app.on_event("startup")
async def startup_event():
    """Initialize service on startup"""
    global service
    service = RecommendationService()
    service.load_items()


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "CSAO Rail Recommendation API",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "ok",
        "model_loaded": service.model is not None,
        "items_loaded": service.items_df is not None,
        "items_count": len(service.items_df) if service.items_df is not None else 0
    }


@app.post("/recommend", response_model=RecommendationResponse)
async def recommend(request: RecommendationRequest):
    """Get recommendations for a cart"""
    
    if service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        response = service.get_recommendations(
            cart_items=request.cart_items,
            user=request.user,
            restaurant=request.restaurant,
            context=request.context,
            n_recommendations=request.n_recommendations
        )
        
        # Check latency
        if response.inference_time_ms > MAX_LATENCY_MS:
            print(f"Warning: High latency {response.inference_time_ms}ms")
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_recommend")
async def batch_recommend(requests: List[RecommendationRequest]):
    """Batch recommendation endpoint"""
    
    if service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    responses = []
    for req in requests:
        try:
            response = service.get_recommendations(
                cart_items=req.cart_items,
                user=req.user,
                restaurant=req.restaurant,
                context=req.context,
                n_recommendations=req.n_recommendations
            )
            responses.append(response)
        except Exception as e:
            responses.append({"error": str(e)})
    
    return responses


# ==================== MAIN ====================

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the API server"""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()

