# data_generator.py
import pandas as pd
import random
from math import sin, cos, sqrt, atan2, radians

POI_TAGS = [
    ("museum", ["art","history","indoor"]),
    ("beach", ["outdoor","relax","water"]),
    ("hiking_trail", ["outdoor","adventure","nature"]),
    ("market", ["food","shopping","outdoor"]),
    ("park", ["outdoor","family","relax"]),
    ("restaurant", ["food","indoor","romance"]),
    ("temple", ["culture","religion","indoor"]),
]

def generate_pois(n=40):
    pois = []
    base_lat, base_lon = 28.6139, 77.2090  # New Delhi center (example)
    for i in range(n):
        t = random.choice(POI_TAGS)
        name = f"{t[0].replace('_',' ').title()} {i+1}"
        tags = t[1]
        # randomize location within ~0.1 deg (~11km) for demo
        lat = base_lat + random.uniform(-0.08, 0.08)
        lon = base_lon + random.uniform(-0.08, 0.08)
        desc = f"{name} is a {', '.join(tags)} place popular with visitors."
        opening = random.choice(["morning", "afternoon", "evening", "all_day"])
        pois.append({
            "poi_id": i+1,
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "tags": ";".join(tags),
            "description": desc,
            "opening": opening
        })
    df = pd.DataFrame(pois)
    df.to_csv("pois.csv", index=False)
    print("Saved pois.csv")

def generate_users(n=10, poi_count=40):
    users = []
    interactions = []
    for uid in range(1, n+1):
        pref_tags = random.sample([tag for _, tags in POI_TAGS for tag in tags], k=2)
        users.append({"user_id": uid, "pref_tags": ";".join(pref_tags)})
        # interactions: user visited / rated few pois
        visited = random.sample(range(1, poi_count+1), k=random.randint(3,8))
        for pid in visited:
            interactions.append({
                "user_id": uid,
                "poi_id": pid,
                "rating": random.choice([3,4,5])  # implicit preference
            })
    pd.DataFrame(users).to_csv("users.csv", index=False)
    pd.DataFrame(interactions).to_csv("interactions.csv", index=False)
    print("Saved users.csv and interactions.csv")

if __name__ == "__main__":
    generate_pois()
    generate_users()
