from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from .recommender import Recommender
import os

class PredictRequest(BaseModel):
    title: str
    top_k: Optional[int] = 5

class PredictResponse(BaseModel):
    recommendations: list

app = FastAPI(title='Movie Recommender API')

# ✅ CORS fix (allow frontend + local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://movie-recommender-frontend.netlify.app",  # deployed frontend
        "http://localhost:5173"  # local dev frontend (vite default port)
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# initialize recommender on startup
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'data', 'movies.csv')
recommender = Recommender(DATA_PATH)

@app.post('/predict')
async def predict(req: PredictRequest):
    recs = recommender.recommend(req.title, top_k=req.top_k or 5)
    return {'recommendations': recs}

@app.get('/')
async def root():
    return {'status': 'ok'}
