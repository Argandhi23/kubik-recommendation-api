from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recommender import CONFIGURATIONS, Recommender, evaluate, load_catalog, load_labels, preprocess_text

ROOT = Path(__file__).resolve().parent
QUERY = "DEMO-001"


class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(ROOT / "catalog.demo.csv")

    def test_both_configurations_return_ordered_unique_ids_without_query(self):
        for configuration in CONFIGURATIONS:
            with self.subTest(configuration=configuration):
                engine = Recommender(self.catalog, configuration)
                ids = engine.recommend(QUERY, 2)
                self.assertEqual(len(ids), 2)
                self.assertEqual(ids[0], "DEMO-002")
                self.assertNotIn(QUERY, ids)
                self.assertEqual(len(set(ids)), len(ids))

    def test_known_product_without_similarity_returns_empty(self):
        engine = Recommender(self.catalog, "unigram")
        self.assertEqual(engine.recommend("DEMO-008", 5), [])

    def test_product_type_matches_across_categories_without_cross_type_fill(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.csv"
            path.write_text(
                "product_id,name,category,product_type\n"
                "pink,Kemeja stripe pink,Womens shirts,Kemeja Stripe\n"
                "green,Kemeja stripe hijau,Mens shirts,kemeja stripe\n"
                "flanel,Kemeja flanel pink,Womens shirts,kemeja flanel\n"
                "jacket,Jaket flanel pink,Jackets,jaket\n",
                encoding="utf-8",
            )
            catalog = load_catalog(path)
        for configuration in CONFIGURATIONS:
            with self.subTest(configuration=configuration):
                engine = Recommender(catalog, configuration)
                self.assertEqual(engine.recommend("pink", 5), ["green"])
                self.assertEqual(engine.recommend("jacket", 5), [])

    def test_catalog_without_product_type_falls_back_to_category(self):
        engine = Recommender(self.catalog, "unigram")
        ids = engine.recommend(QUERY, 5)
        self.assertEqual(set(ids), {"DEMO-002", "DEMO-003", "DEMO-004"})

    def test_unknown_product_is_distinguishable_from_empty(self):
        engine = Recommender(self.catalog, "unigram")
        with self.assertRaises(KeyError):
            engine.recommend("INEXISTENT", 5)

    def test_precision_uses_constant_denominator_and_excludes_queries_below_five_candidates(self):
        catalog = [
            {
                "product_id": f"F-{index}",
                "name": f"Kemeja Flanel Kotak {index}",
                "category": "Shirts",
                "description_clean": "Kemeja lengan panjang motif kotak",
                "material": "katun flanel",
                "color": "hitam",
                "pattern": "kotak",
                "product_type": "kemeja flanel",
            }
            for index in range(1, 7)
        ] + [
            {
                "product_id": "S-1",
                "name": "Kemeja Stripe Pink",
                "category": "Shirts",
                "description_clean": "Kemeja salur garis",
                "material": "katun",
                "color": "pink",
                "pattern": "garis",
                "product_type": "kemeja stripe",
            },
            {
                "product_id": "S-2",
                "name": "Kemeja Stripe Hijau",
                "category": "Shirts",
                "description_clean": "Kemeja salur garis",
                "material": "katun",
                "color": "hijau",
                "pattern": "garis",
                "product_type": "kemeja stripe",
            },
        ]
        labels = {"F-1": {"F-2"}, "S-1": {"S-2"}}
        results = evaluate(catalog, labels)
        self.assertEqual(results["query_count"], 1)
        self.assertEqual(results["excluded_queries"], {"S-1": 1})
        self.assertEqual(set(results["precision_at_5"]), set(CONFIGURATIONS))
        self.assertTrue(all(score == 0.2 for score in results["precision_at_5"].values()))
        self.assertEqual(results["excluded_details"]["S-1"]["candidate_count"], 1)
        self.assertEqual(results["excluded_details"]["S-1"]["relevant_count"], 1)
        self.assertEqual(results["excluded_details"]["S-1"]["matched"]["unigram"], 1)

    def test_evaluate_demo_catalog_excludes_query_with_three_same_type_candidates(self):
        labels = {QUERY: {"DEMO-002"}}
        results = evaluate(self.catalog, labels)
        self.assertEqual(results["query_count"], 0)
        self.assertEqual(results["excluded_queries"], {QUERY: 3})
        self.assertTrue(all(score is None for score in results["precision_at_5"].values()))

    def test_evaluate_shopee_catalog_separates_small_product_types(self):
        shopee_catalog = load_catalog(ROOT / "catalog.shopee.csv")
        shopee_labels = load_labels(ROOT / "relevance.shopee.pilot.json", shopee_catalog)
        results = evaluate(shopee_catalog, shopee_labels)
        self.assertEqual(results["query_count"], 2)
        self.assertEqual(
            results["excluded_queries"],
            {
                "29041281204": 1,
                "52317562154": 0,
                "42722151142": 1,
                "17197136243": 2,
                "18255673277": 1,
            },
        )
        self.assertAlmostEqual(results["precision_at_5"]["unigram"], 0.9)
        self.assertAlmostEqual(results["precision_at_5"]["unigram-bigram"], 0.9)

    def test_demo_labels_never_use_query_as_relevant_result(self):
        labels = load_labels(ROOT / "relevance.demo.json", self.catalog)
        self.assertEqual(len(labels), 2)
        self.assertTrue(all(query not in relevant for query, relevant in labels.items()))

    def test_preprocess_text_normalizes_case_punctuation_typos_and_stopwords(self):
        cleaned = preprocess_text("Kemeja Flanel Vetrano - Bahan yang Halus & Nyaman! (2024)")
        self.assertEqual(cleaned, "kemeja flanel veterano bahan halus nyaman 2024")

    def test_preprocess_text_falls_back_when_all_tokens_are_stopwords(self):
        self.assertEqual(preprocess_text("dan yang di"), "dan yang di")

    def test_recommender_matches_typo_variant_through_preprocessing(self):
        catalog = [
            {
                "product_id": "A",
                "name": "Vetrano Alpha",
                "category": "Shirts",
                "description_clean": "",
                "material": "",
                "color": "",
                "pattern": "",
                "product_type": "kemeja flanel",
            },
            {
                "product_id": "B",
                "name": "Veterano Beta",
                "category": "Tops",
                "description_clean": "",
                "material": "",
                "color": "",
                "pattern": "",
                "product_type": "kemeja flanel",
            },
        ]
        engine = Recommender(catalog, "unigram")
        self.assertEqual(engine.recommend("A", 5), ["B"])


if __name__ == "__main__":
    unittest.main()

