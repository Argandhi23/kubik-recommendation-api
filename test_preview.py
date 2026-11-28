import unittest

from build_preview import build_payload, render_preview
from recommender import ROOT, load_catalog


class PreviewTests(unittest.TestCase):
    def test_preview_uses_ds_master_catalog_for_all_215_products(self):
        catalog = load_catalog(ROOT / "kubik_society_catalog.csv")
        products = build_payload(catalog)
        self.assertEqual(len(products), 215)
        self.assertEqual(len(products["M0001"]["recommendations"]), 5)
        self.assertEqual(len(products["M0149"]["recommendations"]), 5)
        self.assertEqual(len(products["M0060"]["recommendations"]), 4)
        self.assertEqual(products["M0008"]["recommendations"], [])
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
