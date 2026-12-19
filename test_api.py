import asyncio
import json
import os
import unittest
from unittest.mock import patch

from main import _resolve_catalog_path, app, lifespan
from recommender import ROOT


async def asgi_get(path: str, query_string: str = "") -> tuple[int, dict[str, str], dict]:
    status = 500
    headers: dict[str, str] = {}
    body_chunks: list[bytes] = []

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": [(b"accept", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status, headers
        if message["type"] == "http.response.start":
            status = message["status"]
            headers = {
                k.decode("latin1").lower(): v.decode("latin1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            body_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    raw = b"".join(body_chunks).decode("utf-8", errors="replace")
    return status, headers, json.loads(raw) if raw else {}


class ApiTests(unittest.TestCase):
    def test_openapi_schema_includes_try_it_out_examples_and_error_docs(self):
        schema = app.openapi()

        health_op = schema["paths"]["/health"]["get"]
        self.assertTrue(health_op.get("summary"))
        self.assertIn("503", health_op["responses"])

        rec_op = schema["paths"]["/v1/recommendations/{product_id}"]["get"]
        self.assertTrue(rec_op.get("summary"))
        self.assertTrue(rec_op.get("description"))

        params = {param["name"]: param for param in rec_op["parameters"]}
        self.assertIn("examples", params["product_id"])
        self.assertGreaterEqual(len(params["product_id"]["examples"]), 4)
        self.assertEqual(params["product_id"]["schema"].get("maxLength"), 64)
        self.assertTrue(params["limit"].get("description"))

        not_found = rec_op["responses"]["404"]
        self.assertEqual(
            not_found["content"]["application/json"]["example"],
            {"detail": "PRODUCT_NOT_FOUND"},
        )
        self.assertIn("422", rec_op["responses"])

        response_schema = schema["components"]["schemas"]["RecommendationResponse"]
        self.assertTrue(response_schema.get("examples"))

    def test_health_returns_503_when_recommender_not_loaded(self):
        async def run_checks():
            app.state.recommender = None
            status, headers, body = await asgi_get("/health")
            self.assertEqual(status, 503)
            self.assertEqual(body, {"detail": "SERVICE_NOT_READY"})
            self.assertEqual(headers.get("x-content-type-options"), "nosniff")

        asyncio.run(run_checks())

    def test_asgi_endpoints_serve_ds_master_catalog_and_validate_inputs(self):
        async def run_checks():
            catalog_path = str(ROOT / "kubik_society_catalog.csv")
            with patch.dict(
                os.environ,
                {"CATALOG_CSV": catalog_path, "RECOMMENDER_CONFIG": "unigram-bigram-tuned"},
            ):
                async with lifespan(app):
                    status, headers, body = await asgi_get("/health")
                    self.assertEqual(status, 200)
                    self.assertEqual(body, {"status": "ok"})
                    self.assertEqual(headers.get("x-content-type-options"), "nosniff")

                    status, headers, body = await asgi_get("/v1/recommendations/M0001", "limit=5")
                    self.assertEqual(status, 200)
                    self.assertEqual(body["product_id"], "M0001")
                    self.assertEqual(len(body["recommendations"]), 5)
                    self.assertNotIn("M0001", body["recommendations"])
                    self.assertIn("max-age=300", headers.get("cache-control", ""))

                    status, _, body = await asgi_get("/v1/recommendations/M0060", "limit=5")
                    self.assertEqual(status, 200)
                    self.assertEqual(set(body["recommendations"]), {"M0086", "M0090", "M0120"})

                    status, _, body = await asgi_get("/v1/recommendations/M0149", "limit=5")
                    self.assertEqual(status, 200)
                    self.assertEqual(len(body["recommendations"]), 5)

                    status, _, body = await asgi_get("/v1/recommendations/M0008", "limit=5")
                    self.assertEqual(status, 200)
                    self.assertEqual(body["recommendations"], [])

                    for retired in ("UNKNOWN", "M0104", "M0109", "M0148", "M0172", "M0213"):
                        status, _, body = await asgi_get(f"/v1/recommendations/{retired}")
                        self.assertEqual(status, 404)
                        self.assertEqual(body, {"detail": "PRODUCT_NOT_FOUND"})

                    for bad_query in ("limit=0", "limit=6", "limit=abc"):
                        status, _, _ = await asgi_get("/v1/recommendations/M0024", bad_query)
                        self.assertEqual(status, 422)

                    oversized_id = "M" * 65
                    status, _, _ = await asgi_get(f"/v1/recommendations/{oversized_id}")
                    self.assertEqual(status, 422)

                    status, _, _ = await asgi_get("/v1/recommendations/M0024$bad")
                    self.assertEqual(status, 422)

        asyncio.run(run_checks())

    def test_removed_legacy_shopee_env_falls_back_to_ds_catalog(self):
        async def run_checks():
            with patch.dict(os.environ, {"CATALOG_CSV": "catalog.shopee.csv"}):
                async with lifespan(app):
                    status, _, body = await asgi_get("/v1/recommendations/M0024", "limit=5")
                    self.assertEqual(status, 200)
                    self.assertEqual(len(body["recommendations"]), 5)

        asyncio.run(run_checks())

    def test_resolve_catalog_path_blocks_traversal_and_directories(self):
        with patch.dict(os.environ, {"CATALOG_CSV": "../outside.csv"}):
            with self.assertRaises(ValueError):
                _resolve_catalog_path()
        with patch.dict(os.environ, {"CATALOG_CSV": "."}):
            with self.assertRaises(ValueError):
                _resolve_catalog_path()


if __name__ == "__main__":
    unittest.main()
