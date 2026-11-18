from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from recommender import CONFIGURATIONS, ROOT, Recommender, load_catalog


class RecommendationResponse(BaseModel):
    product_id: str
    recommendations: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("CATALOG_CSV", ROOT / "catalog.demo.csv"))
    configuration = os.environ.get("RECOMMENDER_CONFIG", "unigram")
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Invalid RECOMMENDER_CONFIG: {configuration}")
    app.state.recommender = Recommender(load_catalog(path), configuration)
    yield


app = FastAPI(title="Kubik Society Recommendations", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/recommendations/{product_id}", response_model=RecommendationResponse,
         responses={404: {"description": "Unknown product ID"}})
def recommendations(
    product_id: str,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=5)] = 5,
):
    try:
        ranked_ids = request.app.state.recommender.recommend(product_id, limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="PRODUCT_NOT_FOUND") from error
    return RecommendationResponse(product_id=product_id, recommendations=ranked_ids)

