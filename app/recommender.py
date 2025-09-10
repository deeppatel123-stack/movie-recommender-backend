from typing import List, Optional
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class Recommender:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        # Ensure 'title' and 'genres' columns exist; create a combined field
        if 'genres' not in self.df.columns:
            self.df['genres'] = ''
        if 'overview' not in self.df.columns:
            self.df['overview'] = ''
        self.df['combined'] = (self.df['title'].fillna('') + ' ' +
                                self.df['genres'].fillna('') + ' ' +
                                self.df['overview'].fillna(''))
        
        # Build TF-IDF matrix
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.df['combined'])

    # Precompute cosine similarities on the matrix (use linear_kernel for speed)
    # We'll compute similarities on the fly to a queried movie indexs

    def recommend(self, title: str, top_k: int = 5) -> List[dict]:
        # Find best match for the provided title (case-insensitive)
        q = title.strip().lower()
        # create mapping from lowered title to indices
        title_series = self.df['title'].fillna('').astype(str)
        lowering = title_series.str.lower()
        matches = lowering.str.contains(q, regex=False)
        if matches.any():
            idx = matches.idxmax()
        else:
            # fallback: do fuzzy by shortest edit distance (simple) or return empty
            # For simplicity, try exact lower match
            exact = lowering == q
            if exact.any():
                idx = exact.idxmax()
            else:
                # no match found, return empty list
                return []


        # compute cosine similarities between the movie and all others
        cosine_similarities = linear_kernel(self.tfidf_matrix[idx:idx+1], self.tfidf_matrix).flatten()
        # get indices of top matches (exclude itself)
        related_idx = cosine_similarities.argsort()[::-1]
        # exclude same movie index
        related_idx = [i for i in related_idx if i != idx]
        top_idx = related_idx[:top_k]


        results = []
        for i in top_idx:
            row = self.df.iloc[i]
            results.append({
                'title': row['title'],
                'genres': row.get('genres', ''),
                'overview': row.get('overview', ''),
                'index': int(i)
            })
        return results