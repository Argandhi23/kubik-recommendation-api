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
        self.assertGreaterEqual(len(params["product_id"]["examples"]), 3)
        self.assertTrue(params["limit"].get("description"))

        not_found = rec_op["responses"]["404"]
        self.assertEqual(
            not_found["content"]["application/json"]["example"],
            {"detail": "PRODUCT_NOT_FOUND"},
        )
        self.assertIn("422", rec_op["responses"])

        response_schema = schema["components"]["schemas"]["RecommendationResponse"]
        self.assertTrue(response_schema.get("examples"))

    def test_endpoints_serve_shopee_catalog_and_handle_missing_product(self):
        async def run_checks():
            catalog_path = str(ROOT / "catalog.shopee.csv")
            with patch.dict(os.environ, {"CATALOG_CSV": catalog_path, "RECOMMENDER_CONFIG": "unigram"}):
                async with lifespan(app):
                    self.assertEqual(health(), {"status": "ok"})
                    request = SimpleNamespace(app=app)

                    five = recommendations("45014939682", request, limit=5)
                    self.assertEqual(five.product_id, "45014939682")
                    self.assertEqual(len(five.recommendations), 5)
                    self.assertNotIn("45014939682", five.recommendations)

                    one = recommendations("29041281204", request, limit=5)
                    self.assertEqual(one.recommendations, ["43056773899"])

                    empty = recommendations("52317562154", request, limit=5)
                    self.assertEqual(empty.recommendations, [])

                    with self.assertRaises(HTTPException) as ctx:
                        recommendations("UNKNOWN", request, limit=5)
                    self.assertEqual(ctx.exception.status_code, 404)
                    self.assertEqual(ctx.exception.detail, "PRODUCT_NOT_FOUND")

        asyncio.run(run_checks())


if __name__ == "__main__":
    unittest.main()
