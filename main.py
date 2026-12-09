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
                    "product_id": "M0024",
                    "recommendations": ["M0011", "M0002", "M0007", "M0023", "M0003"],
                },
                {
                    "product_id": "M0008",
                    "recommendations": [],
                },
            ]
        }
    )

    product_id: str = Field(description="ID produk sumber sesuai katalog aktif.")
    recommendations: list[str] = Field(
        description="Daftar ID produk serupa dalam urutan kemiripan tertinggi (0 sampai limit)."
    )


def _default_catalog_path():
    ds_catalog = ROOT / "kubik_society_catalog.csv"
    return ds_catalog if ds_catalog.exists() else ROOT / "catalog.demo.csv"


def _resolve_catalog_path():
    env_value = (os.environ.get("CATALOG_CSV") or "").strip()
    if not env_value:
        return _default_catalog_path()
    candidate = Path(env_value)
    if candidate.exists():
        return candidate
    relative = ROOT / env_value
    if relative.exists():
        return relative
    if candidate.name == "catalog.shopee.csv":
        return _default_catalog_path()
    return candidate


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = _resolve_catalog_path()
    configuration = os.environ.get("RECOMMENDER_CONFIG", "unigram-bigram-tuned")
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Invalid RECOMMENDER_CONFIG: {configuration}")
    app.state.recommender = Recommender(load_catalog(path), configuration)
    yield


app = FastAPI(
    title="Kubik Society Recommendations",
    description=(
        "REST API rekomendasi produk serupa Kubik Society (Capstone Asah 2026 A26-CS077). "
        "Menggunakan katalog master DS terbaru (210 produk unik, ID stabil M0001–M0215 tanpa 5 duplikat pensiun: "
        "178 produk aktif Shopee + 32 historis TikTok, 44 kolom) "
        "dengan praolah boilerplate & atribut faktual (material, warna, motif), TF-IDF + tuning, cosine similarity, "
        "dan penyaringan jenis produk."
    ),
    version="0.4.1",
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
            description="ID produk internal sesuai katalog DS (contoh: M0024, M0001, M0060, M0008).",
            openapi_examples={
                "ds_flanel_5_saran": {
                    "summary": "Kemeja Flanel Shadow Plaid (5 saran)",
                    "value": "M0024",
                },
                "ds_jaket_5_saran": {
                    "summary": "Jaket Flanel Leomord Leather (5 saran jaket)",
                    "value": "M0001",
                },
                "ds_tas_5_saran": {
                    "summary": "Mini Kanvas Slingbag Cream (5 saran tas)",
                    "value": "M0149",
                },
                "ds_parfum_3_saran": {
                    "summary": "Eau De Parfum 50ML (3 saran parfum)",
                    "value": "M0060",
                },
                "ds_buku_kosong": {
                    "summary": "Buku Mulai Bisnis (0 saran / kosong)",
                    "value": "M0008",
                },
                "demo": {
                    "summary": "Katalog demo sintetis",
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
