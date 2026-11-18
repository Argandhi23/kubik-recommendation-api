import argparse
import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CONFIGURATIONS = {"unigram": (1, 1), "unigram-bigram": (1, 2)}
REQUIRED_COLUMNS = ("product_id", "name", "category")
TEXT_COLUMNS = ("name", "category", "description_clean", "material", "color", "pattern")
ROOT = Path(__file__).resolve().parent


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


class Recommender:
    def __init__(self, catalog, configuration, holdout=()):
        self.ids = [row["product_id"] for row in catalog]
        self.index = {key: offset for offset, key in enumerate(self.ids)}
        self.product_types = [(row.get("product_type") or row["category"]).casefold()
                              for row in catalog]
        documents = [" ".join(row[column] for column in TEXT_COLUMNS) for row in catalog]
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
    candidate_count = len(catalog) - 1
    eligible = labels if candidate_count >= 5 else {}
    excluded = {} if eligible else {query: candidate_count for query in labels}
    scores = dict.fromkeys(CONFIGURATIONS)

    if eligible:
        for configuration in CONFIGURATIONS:
            engine = Recommender(catalog, configuration, holdout=set(labels))
            per_query = [len(relevant.intersection(engine.recommend(query, 5))) / 5
                         for query, relevant in eligible.items()]
            scores[configuration] = sum(per_query) / len(per_query)

    return {"query_count": len(eligible), "excluded_queries": excluded, "precision_at_5": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare recommendation configurations on labeled queries.")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog.demo.csv")
    parser.add_argument("--labels", type=Path, default=ROOT / "relevance.demo.json")
    args = parser.parse_args()
    catalog = load_catalog(args.catalog)
    print(json.dumps(evaluate(catalog, load_labels(args.labels, catalog)), indent=2))

