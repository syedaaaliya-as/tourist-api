# api.py
from fastapi import FastAPI, Query
from typing import Optional
from recommender import ContextAwareRecommender
import os
import requests

app = FastAPI(title="Context-Aware Tourist Recommender")

# -------------------------
# ROOT ROUTE (IMPORTANT FOR RENDER)
# -------------------------
@app.get("/")
def home():
    return {
        "message": "Tourist API is running successfully!",
        "usage": "Use /recommend?user_pref_text=beach&lat=12.9&lon=77.6"
    }

# Load model
rec = ContextAwareRecommender()


# -------------------------
# SIMPLE WEATHER FETCHER
# -------------------------

OPENWEATHER_KEY = os.environ.get("OPENWEATHER_API_KEY")

def get_simple_weather(lat, lon):
    """Returns: sunny / rainy / cloudy / snow"""
    if not OPENWEATHER_KEY:
        return "sunny"  # fallback

    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={OPENWEATHER_KEY}"
    resp = requests.get(url, timeout=5)

    if resp.status_code != 200:
        return "sunny"

    data = resp.json()
    main = data.get("weather", [{}])[0].get("main", "").lower()

    if "rain" in main or "drizzle" in main or "thunderstorm" in main:
        return "rainy"
    if "snow" in main:
        return "snow"
    if "clear" in main:
        return "sunny"
    
    return "cloudy"


# -------------------------
# MAIN RECOMMENDATION API
# -------------------------

@app.get("/recommend")
def recommend(
    user_pref_text: Optional[str] = Query(None),
    user_pref_tags: Optional[str] = Query(None, description="comma-separated tags"),
    lat: float = Query(28.6139),
    lon: float = Query(77.2090),
    weather: str = Query(None),          # if None → auto-detect
    time_of_day: str = Query("afternoon"),
    topn: int = 10
):

    # Convert tag string into list
    tags = [t.strip() for t in user_pref_tags.split(",")] if user_pref_tags else None

    # Auto detect weather if user does not pass it
    if weather is None:
        weather = get_simple_weather(lat, lon)

    # Call recommender
    results = rec.recommend(
        user_pref_text=user_pref_text,
        user_pref_tags=tags,
        lat=lat,
        lon=lon,
        weather=weather,
        time_of_day=time_of_day,
        topn=topn
    )

    return {
        "location": {"lat": lat, "lon": lon},
        "weather_used": weather,
        "results": results
    }
