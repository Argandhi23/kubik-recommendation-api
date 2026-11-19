from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as PathParam, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from recommender import CONFIGURATIONS, ROOT, Recommender, load_catalog


class RecommendationResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "product_id": "45014939682",
                    "recommendations": [
                        "48918668892",
                        "45818909422",
                        "48068592738",
                        "57468266613",
                        "56364921761",
                    ],
                },
                {
                    "product_id": "52317562154",
                    "recommendations": [],
                },
            ]
        }
    )

    product_id: str = Field(description="ID produk sumber sesuai katalog aktif.")
    recommendations: list[str] = Field(
        description="Daftar ID produk serupa dalam urutan kemiripan tertinggi (0 sampai limit)."
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("CATALOG_CSV", ROOT / "catalog.demo.csv"))
    configuration = os.environ.get("RECOMMENDER_CONFIG", "unigram")
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Invalid RECOMMENDER_CONFIG: {configuration}")
    app.state.recommender = Recommender(load_catalog(path), configuration)
    yield


app = FastAPI(
    title="Kubik Society Recommendations",
    description=(
        "REST API rekomendasi produk serupa Kubik Society (Capstone Asah 2026 A26-CS077). "
        "Menggunakan praolah teks, TF-IDF, cosine similarity, dan penyaringan jenis produk."
    ),
    version="0.2.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    summary="Cek status layanan",
    description="Mengembalikan status aktif setelah katalog berhasil dimuat saat startup.",
)
def health():
    return {"status": "ok"}


@app.get(
    "/v1/recommendations/{product_id}",
    response_model=RecommendationResponse,
    summary="Ambil rekomendasi produk serupa",
    description=(
        "Mengembalikan hingga 5 ID produk sejenis yang paling mirip secara berurutan. "
        "Produk asal tidak pernah disertakan. Mengembalikan daftar kosong jika belum ada "
        "produk sejenis yang cocok di katalog."
    ),
    responses={
        404: {
            "description": "ID produk tidak ditemukan pada katalog model aktif.",
            "content": {
                "application/json": {
                    "example": {"detail": "PRODUCT_NOT_FOUND"}
                }
            },
        }
    },
)
def recommendations(
    product_id: Annotated[
        str,
        PathParam(
            description="ID produk sesuai katalog aktif (string).",
            openapi_examples={
                "flanel_5_saran": {
                    "summary": "Kemeja Flanel Shadow Plaid (5 saran)",
                    "value": "45014939682",
                },
                "stripe_1_saran": {
                    "summary": "Kemeja Stripe Salur Pink (1 saran)",
                    "value": "29041281204",
                },
                "jaket_kosong": {
                    "summary": "Jaket Flanel Wood (0 saran / kosong)",
                    "value": "52317562154",
                },
                "demo": {
                    "summary": "Produk katalog demo",
                    "value": "DEMO-001",
                },
            },
        ),
    ],
    request: Request,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=5,
            description="Jumlah maksimum rekomendasi yang dikembalikan (rentang 1 sampai 5).",
        ),
    ] = 5,
):
    try:
        ranked_ids = request.app.state.recommender.recommend(product_id, limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="PRODUCT_NOT_FOUND") from error
    return RecommendationResponse(product_id=product_id, recommendations=ranked_ids)

