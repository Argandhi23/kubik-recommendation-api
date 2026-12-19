from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Path as PathParam, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from recommender import CONFIGURATIONS, ROOT, Recommender, load_catalog


class HealthResponse(BaseModel):
    status: Literal["ok"] = Field(description="Status kesiapan layanan rekomendasi.")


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


def _default_catalog_path() -> Path:
    ds_catalog = ROOT / "kubik_society_catalog.csv"
    return ds_catalog if ds_catalog.exists() else ROOT / "catalog.demo.csv"


def _resolve_catalog_path() -> Path:
    env_value = (os.environ.get("CATALOG_CSV") or "").strip()
    if not env_value:
        return _default_catalog_path()

    raw = Path(env_value)
    if raw.name == "catalog.shopee.csv" and len(raw.parts) == 1:
        return _default_catalog_path()

    candidate = raw if raw.is_absolute() else (ROOT / raw)
    resolved = candidate.resolve()
    root_resolved = ROOT.resolve()

    if not resolved.is_relative_to(root_resolved):
        raise ValueError("CATALOG_CSV must resolve inside the application directory")
    if not resolved.is_file() or resolved.suffix.lower() != ".csv":
        raise ValueError(f"CATALOG_CSV must point to an existing .csv file: {resolved.name}")
    return resolved


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = _resolve_catalog_path()
    configuration = os.environ.get("RECOMMENDER_CONFIG", "unigram-bigram-tuned")
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Invalid RECOMMENDER_CONFIG: {configuration}")
    app.state.recommender = Recommender(load_catalog(path), configuration)
    yield
    app.state.recommender = None


app = FastAPI(
    title="Kubik Society Recommendations",
    description=(
        "REST API rekomendasi produk serupa Kubik Society (Capstone Asah 2026 A26-CS077). "
        "Menggunakan katalog master DS terbaru (218 produk unik, ID stabil M0001–M0223 tanpa 5 duplikat pensiun: "
        "186 produk Shopee live + 32 historis TikTok, 44 kolom) "
        "dengan praolah boilerplate & atribut faktual (material, warna, motif), TF-IDF + tuning, cosine similarity, "
        "dan penyaringan jenis produk."
    ),
    version="0.4.2",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "INTERNAL_SERVER_ERROR"})


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Cek status layanan",
    description="Mengembalikan status aktif setelah katalog berhasil dimuat saat startup.",
    responses={
        503: {
            "description": "Model rekomendasi belum siap melayani permintaan.",
            "content": {"application/json": {"example": {"detail": "SERVICE_NOT_READY"}}},
        }
    },
)
async def health(request: Request):
    if getattr(request.app.state, "recommender", None) is None:
        raise HTTPException(status_code=503, detail="SERVICE_NOT_READY")
    return HealthResponse(status="ok")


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
        },
        503: {
            "description": "Model rekomendasi belum siap melayani permintaan.",
            "content": {"application/json": {"example": {"detail": "SERVICE_NOT_READY"}}},
        },
    },
)
async def recommendations(
    product_id: Annotated[
        str,
        PathParam(
            min_length=1,
            max_length=64,
            pattern=r"^[A-Za-z0-9_-]+$",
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
    response: Response,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=5,
            description="Jumlah maksimum rekomendasi yang dikembalikan (rentang 1 sampai 5).",
        ),
    ] = 5,
):
    recommender = getattr(request.app.state, "recommender", None)
    if recommender is None:
        raise HTTPException(status_code=503, detail="SERVICE_NOT_READY")

    try:
        ranked_ids = recommender.recommend(product_id, limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="PRODUCT_NOT_FOUND") from error

    response.headers["Cache-Control"] = "public, max-age=300"
    return RecommendationResponse(product_id=product_id, recommendations=ranked_ids)
