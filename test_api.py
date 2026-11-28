import asyncio
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from main import app, health, lifespan, recommendations
from recommender import ROOT


class ApiTests(unittest.TestCase):
    def test_openapi_schema_includes_try_it_out_examples_and_error_docs(self):
        schema = app.openapi()

        health_op = schema["paths"]["/health"]["get"]
        self.assertTrue(health_op.get("summary"))

        rec_op = schema["paths"]["/v1/recommendations/{product_id}"]["get"]
        self.assertTrue(rec_op.get("summary"))
        self.assertTrue(rec_op.get("description"))

        params = {param["name"]: param for param in rec_op["parameters"]}
        self.assertIn("examples", params["product_id"])
        self.assertGreaterEqual(len(params["product_id"]["examples"]), 4)
        self.assertTrue(params["limit"].get("description"))

        not_found = rec_op["responses"]["404"]
        self.assertEqual(
            not_found["content"]["application/json"]["example"],
            {"detail": "PRODUCT_NOT_FOUND"},
        )
        self.assertIn("422", rec_op["responses"])

        response_schema = schema["components"]["schemas"]["RecommendationResponse"]
        self.assertTrue(response_schema.get("examples"))

    def test_endpoints_serve_ds_master_catalog_with_internal_ids(self):
        async def run_checks():
            catalog_path = str(ROOT / "kubik_society_catalog.csv")
            with patch.dict(
                os.environ,
                {"CATALOG_CSV": catalog_path, "RECOMMENDER_CONFIG": "unigram-bigram-tuned"},
            ):
                async with lifespan(app):
                    self.assertEqual(health(), {"status": "ok"})
                    request = SimpleNamespace(app=app)

                    jackets = recommendations("M0001", request, limit=5)
                    self.assertEqual(jackets.product_id, "M0001")
                    self.assertEqual(len(jackets.recommendations), 5)
                    self.assertNotIn("M0001", jackets.recommendations)

                    perfumes = recommendations("M0060", request, limit=5)
                    self.assertEqual(set(perfumes.recommendations), {"M0086", "M0090", "M0109", "M0120"})

                    slingbags = recommendations("M0149", request, limit=5)
                    self.assertEqual(len(slingbags.recommendations), 5)
                    self.assertNotIn("M0149", slingbags.recommendations)

                    book = recommendations("M0008", request, limit=5)
                    self.assertEqual(book.recommendations, [])

                    with self.assertRaises(HTTPException) as ctx:
                        recommendations("UNKNOWN", request, limit=5)
                    self.assertEqual(ctx.exception.status_code, 404)
                    self.assertEqual(ctx.exception.detail, "PRODUCT_NOT_FOUND")

        asyncio.run(run_checks())

    def test_removed_legacy_shopee_env_falls_back_to_ds_catalog(self):
        async def run_checks():
            with patch.dict(os.environ, {"CATALOG_CSV": "catalog.shopee.csv"}):
                async with lifespan(app):
                    request = SimpleNamespace(app=app)
                    result = recommendations("M0024", request, limit=5)
                    self.assertEqual(len(result.recommendations), 5)

        asyncio.run(run_checks())


if __name__ == "__main__":
    unittest.main()
