import unittest

from build_preview import build_payload, render_preview
from recommender import ROOT, load_catalog


class PreviewTests(unittest.TestCase):
    def test_preview_uses_shopee_results_for_every_product(self):
        catalog = load_catalog(ROOT / "catalog.shopee.csv")
        products = build_payload(catalog)
        self.assertEqual(len(products), 31)
        cases = {"52317562154": 0, "29041281204": 1, "45014939682": 5}
        for product_id, count in cases.items():
            with self.subTest(product_id=product_id):
                self.assertEqual(len(products[product_id]["recommendations"]), count)
        self.assertEqual(products["29041281204"]["recommendations"], ["43056773899"])
        for product_id, product in products.items():
            for related in product["recommendations"]:
                self.assertNotEqual(related, product_id)
                self.assertEqual(products[related]["type"], product["type"])

    def test_preview_can_embed_catalog_text_without_closing_script_tag(self):
        html = render_preview({"demo": {"name": "</script><b>", "recommendations": []}})
        self.assertIn(r"\u003c/script>\u003cb>", html)
        self.assertNotIn("</script><b>", html)


if __name__ == "__main__":
    unittest.main()

