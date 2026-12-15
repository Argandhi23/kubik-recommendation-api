from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recommender import (
    CONFIGURATIONS,
    Recommender,
    analyze_catalog,
    evaluate,
    load_catalog,
    load_labels,
    preprocess_text,
    strip_boilerplate,
)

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

    def test_strip_boilerplate_removes_store_notes_and_keeps_product_specs(self):
        raw = (
            "Welcome to Clothing Company\n"
            "Material : Cotton Flanel Combination Leather\n"
            "Button : Iron Button\n"
            "Zipper : YKK\n"
            "Catatan\n"
            "- Jika terdapat kesalahan dapat dilakukan return barang.\n"
            "- Produk kami BERGARANSI 100%\n"
            "- HARAP MEMBUAT VIDEO UNBOXING\n"
            "Sekian guys terimakasih dan jangan lupa order yaaa."
        )
        cleaned = strip_boilerplate(raw)
        self.assertIn("Cotton Flanel Combination Leather", cleaned)
        self.assertIn("Iron Button", cleaned)
        self.assertNotIn("Welcome", cleaned)
        self.assertNotIn("UNBOXING", cleaned)
        self.assertNotIn("BERGARANSI", cleaned)

        pure_boilerplate = (
            "Welcome to Clothing Company\n"
            "SIZE EURO (LUAR NEGERI) HARAP DOWNSIZE BILA SERING MEMAKAI FLANEL LOKAL\n"
            "Catatan\n- HARAP MEMBUAT VIDEO UNBOXING\nSekian guys terimakasih"
        )
        self.assertEqual(strip_boilerplate(pure_boilerplate), "")

    def test_load_catalog_supports_ds_master_csv_and_refines_lainnya(self):
        ds_catalog = load_catalog(ROOT / "kubik_society_catalog.csv")
        self.assertEqual(len(ds_catalog), 218)
        by_id = {row["product_id"]: row for row in ds_catalog}
        for retired_id in ("M0104", "M0109", "M0148", "M0172", "M0213"):
            self.assertNotIn(retired_id, by_id)
        for new_id in ("M0216", "M0217", "M0218", "M0219", "M0220", "M0221", "M0222", "M0223"):
            self.assertIn(new_id, by_id)

        self.assertEqual(by_id["M0002"]["description_clean"], "")
        self.assertIn("Cotton Flanel Combination Leather", by_id["M0001"]["description_clean"])
        self.assertNotIn("UNBOXING", by_id["M0001"]["description_clean"])

        self.assertEqual(by_id["M0001"]["product_type"], "jaket")
        self.assertEqual(by_id["M0060"]["product_type"], "parfum")
        self.assertEqual(by_id["M0101"]["product_type"], "hoodie")
        self.assertEqual(by_id["M0098"]["product_type"], "topi")
        self.assertEqual(by_id["M0067"]["product_type"], "tas")
        self.assertEqual(by_id["M0094"]["product_type"], "cardigan knitwear")
        self.assertEqual(by_id["M0084"]["product_type"], "t-shirt")
        self.assertEqual(by_id["M0059"]["product_type"], "kemeja")
        self.assertEqual(by_id["M0120"]["product_type"], "parfum")
        self.assertEqual(by_id["M0121"]["product_type"], "fullset")
        self.assertEqual(by_id["M0147"]["product_type"], "asbak")
        self.assertEqual(by_id["M0166"]["product_type"], "stiker")

    def test_recommender_on_ds_catalog_keeps_same_type_and_matches_bilingual_colors(self):
        ds_catalog = load_catalog(ROOT / "kubik_society_catalog.csv")
        by_id = {row["product_id"]: row for row in ds_catalog}
        engine = Recommender(ds_catalog, "unigram-tuned")

        jackets = engine.recommend("M0001", 5)
        self.assertEqual(len(jackets), 5)
        self.assertTrue(all(by_id[item]["product_type"] == "jaket" for item in jackets))

        perfumes = engine.recommend("M0060", 5)
        self.assertEqual(set(perfumes), {"M0086", "M0090", "M0120"})

        self.assertEqual(engine.recommend("M0008", 5), [])
        self.assertEqual(engine.recommend("M0164", 5), [])
        self.assertEqual(engine.recommend("M0147", 5), ["M0163"])

        hand_eyes = engine.recommend("M0084", 5)
        self.assertIn("M0085", hand_eyes[:2])

        stripe_green = engine.recommend("M0022", 5)
        self.assertTrue(all(by_id[item]["product_type"] == "kemeja stripe" for item in stripe_green))
        self.assertTrue({"M0009", "M0042", "M0044"}.issubset(set(stripe_green[:4])))

        slingbags = engine.recommend("M0149", 5)
        self.assertEqual(len(slingbags), 5)
        self.assertTrue(all(by_id[item]["product_type"] == "tas" for item in slingbags))
        self.assertTrue({"M0156", "M0160"}.issubset(set(slingbags[:2])))

    def test_analyze_catalog_reports_class_distribution_and_description_coverage(self):
        ds_catalog = load_catalog(ROOT / "kubik_society_catalog.csv")
        stats = analyze_catalog(ds_catalog)
        self.assertEqual(stats["total_products"], 218)
        self.assertIn("kemeja flanel", stats["eligible_types"])
        self.assertIn("jaket", stats["eligible_types"])
        self.assertIn("tas", stats["eligible_types"])
        self.assertIn("buku", stats["small_types"])
        self.assertGreater(stats["imbalance_ratio"], 10)
        self.assertGreater(stats["clean_description_empty"], 150)
        self.assertEqual(
            stats["clean_description_filled"] + stats["clean_description_empty"],
            218,
        )

    def test_tuned_configurations_are_available_in_configurations(self):
        self.assertIn("unigram", CONFIGURATIONS)
        self.assertIn("unigram-bigram", CONFIGURATIONS)
        self.assertIn("unigram-tuned", CONFIGURATIONS)
        self.assertIn("unigram-bigram-tuned", CONFIGURATIONS)

    def test_evaluate_ds_pilot_reports_precision_at_5_and_precision_at_3(self):
        ds_catalog = load_catalog(ROOT / "kubik_society_catalog.csv")
        ds_labels = load_labels(ROOT / "relevance.ds.pilot.json", ds_catalog)
        results = evaluate(ds_catalog, ds_labels)
        self.assertEqual(results["query_count"], 12)
        self.assertEqual(set(results["excluded_queries"]), {"M0060", "M0016", "M0101", "M0008"})
        self.assertGreaterEqual(
            results["precision_at_5"]["unigram-bigram-tuned"],
            results["precision_at_5"]["unigram"],
        )
        self.assertGreater(
            results["precision_at_5"]["unigram-bigram-tuned"],
            results["precision_at_5"]["unigram-bigram"],
        )
        self.assertGreaterEqual(
            results["precision_at_5"]["unigram-bigram-tuned"],
            results["precision_at_5"]["unigram-tuned"],
        )
        self.assertEqual(results["precision_at_3"]["unigram-bigram-tuned"], 1.0)
        self.assertGreater(
            results["precision_at_3"]["unigram-bigram-tuned"],
            results["precision_at_3"]["unigram-bigram"],
        )

    def test_preprocess_text_normalizes_owner_catalog_typos_and_compounds(self):
        cleaned = preprocess_text("Bandana Leoparf Asbak Coffe Mocca Coklat Brawjiaya Strip T-Shirt Grow Up RedBlack")
        self.assertEqual(
            cleaned,
            "bandana leopard asbak coffee mocha cokelat brawijaya stripe kaos growup merah hitam",
        )

    def test_recommender_matches_compound_and_glued_color_variants_in_ds_catalog(self):
        ds_catalog = load_catalog(ROOT / "kubik_society_catalog.csv")
        by_id = {row["product_id"]: row for row in ds_catalog}
        self.assertEqual(by_id["M0013"]["material"], "Stainless Steel")
        self.assertEqual(by_id["M0015"]["material"], "Polycarbonate")
        engine = Recommender(ds_catalog, "unigram-bigram-tuned")
        self.assertEqual(engine.recommend("M0102", 5)[0], "M0192")
        self.assertEqual(engine.recommend("M0192", 5)[0], "M0102")


if __name__ == "__main__":
    unittest.main()

