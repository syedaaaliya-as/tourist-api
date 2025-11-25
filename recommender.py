# recommender.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from haversine import haversine, Unit

class ContextAwareRecommender:
    def __init__(self, pois_csv="pois.csv"):
        self.pois = pd.read_csv(pois_csv)
        self._build_content_model()

    def _build_content_model(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=2000
        )

        # TF-IDF of descriptions
        self.tfidf = self.vectorizer.fit_transform(
            self.pois["description"].fillna("")
        )

        # Build tag list
        tagset = set()
        for tags in self.pois["tags"].fillna(""):
            tagset.update(tags.split(";"))

        self.tag_list = sorted(list(tagset))

        def tags_to_vec(ts):
            vec = np.zeros(len(self.tag_list))
            for t in ts.split(";"):
                if t in self.tag_list:
                    vec[self.tag_list.index(t)] = 1
            return vec

        self.pois["tag_vec"] = list(
            self.pois["tags"].fillna("").apply(tags_to_vec)
        )

    def recommend(
        self,
        user_pref_text=None,
        user_pref_tags=None,
        lat=28.6139,
        lon=77.2090,
        weather="sunny",
        time_of_day="afternoon",
        topn=10,
        alpha=0.7
    ):
        user_location = (lat, lon)

        # ---------------------------- CONTENT SCORE ----------------------------
        if user_pref_text:
            q_vec = self.vectorizer.transform([user_pref_text])
            content_sim = linear_kernel(q_vec, self.tfidf).flatten()
        else:
            content_sim = np.zeros(len(self.pois))

        if user_pref_tags:
            if isinstance(user_pref_tags, str):
                user_pref_tags = [t.strip() for t in user_pref_tags.split(",")]

            tag_pref_vec = np.zeros(len(self.tag_list))
            for t in user_pref_tags:
                if t in self.tag_list:
                    tag_pref_vec[self.tag_list.index(t)] = 1

            tag_scores = np.array(self.pois["tag_vec"].tolist()).dot(tag_pref_vec)
            content_sim = np.maximum(content_sim, tag_scores)

        # Normalize
        if content_sim.max() > 0:
            content_score = content_sim / content_sim.max()
        else:
            content_score = content_sim

        # ---------------------------- CONTEXT SCORE ----------------------------

        # Distance score (closer is better)
        dists = []
        for _, row in self.pois.iterrows():
            poi_loc = (row["latitude"], row["longitude"])
            dists.append(haversine(user_location, poi_loc))

        dists = np.array(dists)
        dist_score = 1 / (1 + dists / 5.0)

        # Time-of-day compatibility
        time_score = np.array([
            1.0 if (row["opening"] == time_of_day or row["opening"] == "all_day")
            else 0.6
            for _, row in self.pois.iterrows()
        ])

        # Weather suitability simple heuristics
        weather_score = []
        for _, row in self.pois.iterrows():
            tags = row["tags"]
            score = 1.0
            if weather == "rainy":
                if "beach" in tags or "outdoor" in tags:
                    score = 0.5
            elif weather == "sunny":
                if "beach" in tags or "outdoor" in tags:
                    score = 1.1
            weather_score.append(score)

        weather_score = np.array(weather_score)

        # Combine context
        context_score = dist_score * time_score * weather_score
        context_score = context_score / (context_score.max() if context_score.max() > 0 else 1)

        # ---------------------------- FINAL SCORE ----------------------------
        final_score = alpha * content_score + (1 - alpha) * context_score

        # Top-N sorting
        idx = np.argsort(-final_score)[:topn]

        results = self.pois.iloc[idx].copy()
        results["score"] = final_score[idx]

        return results[
            ["poi_id", "name", "latitude", "longitude", "tags", "opening", "score"]
        ].to_dict(orient="records")
