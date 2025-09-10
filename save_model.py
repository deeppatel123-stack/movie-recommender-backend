# backend/save_model.py
from app.recommender import Recommender   # tumhare class ka import path
import joblib

# load/initialise recommender (yaha csv path adjust karo)
rec = Recommender('app/data/movies.csv')

# save
joblib.dump(rec, 'recommender.joblib')
print("Saved recommender.joblib")
