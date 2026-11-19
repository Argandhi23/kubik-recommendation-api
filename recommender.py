import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CONFIGURATIONS = {"unigram": (1, 1), "unigram-bigram": (1, 2)}
REQUIRED_COLUMNS = ("product_id", "name", "category")
TEXT_COLUMNS = ("name", "category", "description_clean", "material", "color", "pattern")
STOPWORDS = frozenset({
    "dan", "yang", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "pada",
    "atau", "tidak", "kamu", "akan", "ada", "bisa", "sudah", "telah", "adalah",
    "oleh", "juga", "sebagai", "agar", "serta", "dalam", "secara", "bukan",
    "namun", "hanya", "hingga", "saat", "setiap", "para", "tersebut", "lain",
    "the", "and", "of", "in", "for", "with", "to", "a", "an",
})
TOKEN_NORMALIZATION = {
    "vetrano": "veterano",
    "flannel": "flanel",
    "hearthbreak": "heartbreak",
    "shoping": "shopping",
    "stylis": "stylish",
    "tshirt": "kaos",
}
ROOT = Path(__file__).resolve().parent


def preprocess_text(text):
    tokens = re.sub(r"[^a-z0-9]+", " ", (text or "").casefold()).split()
    normalized = [TOKEN_NORMALIZATION.get(token, token) for token in tokens]
    filtered = [token for token in normalized if token not in STOPWORDS]
    return " ".join(filtered or normalized)


def load_catalog(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(REQUIRED_COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError("CSV requires product_id, name, and category columns")

        catalog = []
        seen = set()
        for line_number, raw in enumerate(reader, start=2):
            if None in raw or any(raw[column] is None for column in REQUIRED_COLUMNS):
                raise ValueError(f"Invalid CSV row at line {line_number}")
            row = {column: " ".join((raw.get(column) or "").split())
                   for column in ("product_id", *TEXT_COLUMNS, "product_type")}
            identifier = row["product_id"] = raw["product_id"].strip()
            if not all(row[column] for column in REQUIRED_COLUMNS) or identifier in seen:
                raise ValueError(f"Missing required value or duplicate ID at line {line_number}")
            seen.add(identifier)
            catalog.append(row)

        if not catalog:
            raise ValueError("Catalog must contain at least one product")
        return catalog


def product_type_of(row):
    return (row.get("product_type") or row["category"]).casefold()


class Recommender:
    def __init__(self, catalog, configuration, holdout=()):
        self.ids = [row["product_id"] for row in catalog]
        self.index = {key: offset for offset, key in enumerate(self.ids)}
        self.product_types = [product_type_of(row) for row in catalog]
        documents = [
            preprocess_text(" ".join(row[column] for column in TEXT_COLUMNS))
            for row in catalog
        ]
        training_documents = [doc for key, doc in zip(self.ids, documents) if key not in holdout]
        if not training_documents:
            raise ValueError("Evaluation requires at least one catalog row outside the holdout")

        vectorizer = TfidfVectorizer(ngram_range=CONFIGURATIONS[configuration])
        vectorizer.fit(training_documents)
        self.matrix = vectorizer.transform(documents)

    def recommend(self, product_id, limit):
        query_index = self.index[product_id]
        scores = cosine_similarity(self.matrix[query_index], self.matrix)[0]
        query_type = self.product_types[query_index]
        candidates = [(identifier, score)
                      for identifier, candidate_type, score in zip(self.ids, self.product_types, scores)
                      if identifier != product_id and candidate_type == query_type and score > 0]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        return [identifier for identifier, _ in candidates[:limit]]


def load_labels(path, catalog):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Labels must map at least one query ID to a list of relevant product IDs")
    ids = {row["product_id"] for row in catalog}
    labels = {}
    for query, relevant in raw.items():
        if query not in ids or not isinstance(relevant, list):
            raise ValueError(f"Invalid labels for query {query}")
        if any(not isinstance(item, str) or item not in ids or item == query for item in relevant):
            raise ValueError(f"Label references an unknown product or the query itself: {query}")
        if len(relevant) != len(set(relevant)):
            raise ValueError(f"Duplicate relevance label for query {query}")
        labels[query] = set(relevant)
    return labels


def evaluate(catalog, labels):
    type_by_id = {row["product_id"]: product_type_of(row) for row in catalog}
    type_counts = Counter(type_by_id.values())

    eligible = {}
    excluded = {}
    for query, relevant in labels.items():
        same_type_candidates = type_counts[type_by_id[query]] - 1
        if same_type_candidates >= 5:
            eligible[query] = relevant
        else:
            excluded[query] = same_type_candidates

    scores = dict.fromkeys(CONFIGURATIONS)
    per_query_scores = {configuration: {} for configuration in CONFIGURATIONS}
    excluded_details = {
        query: {
            "candidate_count": count,
            "relevant_count": len(labels[query]),
            "matched": {},
        }
        for query, count in excluded.items()
    }

    can_fit = len(catalog) > len(labels)
    if eligible or can_fit:
        for configuration in CONFIGURATIONS:
            engine = Recommender(catalog, configuration, holdout=set(labels))
            if eligible:
                for query, relevant in eligible.items():
                    per_query_scores[configuration][query] = (
                        len(relevant.intersection(engine.recommend(query, 5))) / 5
                    )
                scores[configuration] = (
                    sum(per_query_scores[configuration].values()) / len(eligible)
                )
            for query in excluded:
                excluded_details[query]["matched"][configuration] = len(
                    labels[query].intersection(engine.recommend(query, 5))
                )

    return {
        "query_count": len(eligible),
        "precision_at_5": scores,
        "per_query_precision_at_5": per_query_scores,
        "excluded_queries": excluded,
        "excluded_details": excluded_details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare recommendation configurations on labeled queries.")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog.demo.csv")
    parser.add_argument("--labels", type=Path, default=ROOT / "relevance.demo.json")
    args = parser.parse_args()
    catalog = load_catalog(args.catalog)
    print(json.dumps(evaluate(catalog, load_labels(args.labels, catalog)), indent=2))

