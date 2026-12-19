import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CONFIGURATIONS = {
    "unigram": {"ngram_range": (1, 1), "sublinear_tf": False, "name_weight": 1},
    "unigram-bigram": {"ngram_range": (1, 2), "sublinear_tf": False, "name_weight": 1},
    "unigram-tuned": {"ngram_range": (1, 1), "sublinear_tf": True, "name_weight": 2},
    "unigram-bigram-tuned": {"ngram_range": (1, 2), "sublinear_tf": True, "name_weight": 2},
}
REQUIRED_COLUMNS = ("product_id", "name", "category")
DS_NAME_COLUMNS = (
    "product_name_raw",
    "product_name_shopee",
    "product_name_tiktok",
    "produk_name_tiktok",
)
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
    "vete": "veterano",
    "worlwide": "worldwide",
    "flannel": "flanel",
    "jacket": "jaket",
    "workjaket": "workjacket",
    "tshirt": "kaos",
    "tshirts": "kaos",
    "tees": "kaos",
    "hearthbreak": "heartbreak",
    "hearthbreaker": "heartbreaker",
    "shoping": "shopping",
    "stylis": "stylish",
    "parfume": "parfum",
    "accesories": "aksesoris",
    "accessories": "aksesoris",
    "leoparf": "leopard",
    "brawjiaya": "brawijaya",
    "bline": "beline",
    "grafity": "graffiti",
    "cloting": "clothing",
    "yarnded": "yarndyed",
    "kanvas": "canvas",
    "coffe": "coffee",
    "mocca": "mocha",
    "coklat": "cokelat",
    "salur": "stripe",
    "strip": "stripe",
    "garis": "stripe",
    "black": "hitam",
    "white": "putih",
    "green": "hijau",
    "blue": "biru",
    "grey": "abu",
    "gray": "abu",
    "red": "merah",
    "brown": "cokelat",
    "yellow": "kuning",
    "cream": "krem",
    "orange": "oranye",
}
PHRASE_NORMALIZATION = (
    (re.compile(r"(?i)\bt[\s\-]+shirts?\b"), " kaos "),
    (re.compile(r"(?i)\bgrow\s+up\b"), " growup "),
    (re.compile(r"(?i)\bredblack\b"), " merah hitam "),
    (re.compile(r"(?i)\bshoulder\s+bag\b"), " shoulderbag "),
    (re.compile(r"(?i)\bsling\s+bag\b"), " slingbag "),
    (re.compile(r"(?i)\btote\s+bag\b"), " totebag "),
    (re.compile(r"(?i)\bshort\s+pants\b"), " shortpants "),
    (re.compile(r"(?i)\blong\s+pants\b"), " longpants "),
    (re.compile(r"(?i)\bshort\s+shirt\b"), " shortshirt "),
    (re.compile(r"(?i)\blong\s+shirt\b"), " longshirt "),
    (re.compile(r"(?i)\bwork\s+jacket\b"), " workjacket "),
    (re.compile(r"(?i)\bwork\s+shirt\b"), " workshirt "),
    (re.compile(r"(?i)\bhalf\s+zipper\b"), " halfzipper "),
    (re.compile(r"(?i)\blong\s+stripe\b"), " longstripe "),
)
BOILERPLATE_CUTOFF_PATTERNS = (
    re.compile(r"(?is)\bcatatan\b.*"),
    re.compile(r"(?is)\bproduk\s+original\b.*"),
    re.compile(r"(?is)\bsekian\s+guys\b.*"),
    re.compile(r"(?is)\bhappy\s+shop+ing\b.*"),
    re.compile(r"(?is)\bnote\s*:\s*warna\s+pada\s+foto\b.*"),
)
BOILERPLATE_LINE_PATTERNS = (
    re.compile(r"(?im)^\s*welcome\s+to\b.*$"),
    re.compile(r"(?im)^\s*baca\s+deskripsi\s+sebelum\s+order.*$"),
    re.compile(r"(?im)^\s*size\s+euro\b.*$"),
    re.compile(r"(?im)^\s*berat\s+badan\s+model\b.*$"),
    re.compile(r"(?im)^\s*tinggi\s+badan\s+model\b.*$"),
    re.compile(r"(?im)^\s*size\s+[smlx]+\s*$"),
    re.compile(r"(?im)^\s*size\s+chart\s*:.*$"),
    re.compile(r"(?im)^\s*(?:s|m|l|xl|xxl)\s*\(\s*\d+.*$"),
    re.compile(r"(?im)^\s*(?:lingkar\s+dada|panjang\s+baju|panjang\s+kebawah)\b.*$"),
    re.compile(r"(?im)^\s*khusus\s+untuk\s+pembelian\b.*$"),
    re.compile(r"(?im)^\s*[-*]?\s*free\s+stiker\b.*$"),
    re.compile(r"(?im)^\s*(?:spesifikasi|keunggulan)\s*:?\s*$"),
    re.compile(r"(?i)-\s*packing\s+bubblewrap.*"),
    re.compile(r"(?i)\bsticker\s+jolife\b"),
)
BRAND_NOISE_PATTERNS = (
    re.compile(r"(?i)\bkubik\s*soc?iety\b"),
    re.compile(r"(?i)\b(?:the)?k(?:u)?b(?:i)?kscty\b"),
    re.compile(r"(?i)\bkaos\s+pria\s+wanita\s+clothing\s+distro\b"),
)
SIZE_TOKENS = frozenset({"xs", "s", "m", "l", "xl", "xxl", "xxxl", "all size"})
ROOT = Path(__file__).resolve().parent


def strip_boilerplate(text):
    cleaned = str(text or "")
    for pattern in BOILERPLATE_CUTOFF_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    for pattern in BOILERPLATE_LINE_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return " ".join(cleaned.split())


def refine_product_type(category, name):
    base = " ".join((category or "").split()).casefold()
    if base and base != "lainnya":
        return base

    text = " ".join((name or "").split()).casefold()
    if "parfum" in text:
        return "parfum"
    if "hoodie" in text:
        return "hoodie"
    if any(word in text for word in ("beanie", "topi")) or re.search(r"\bcap\b", text):
        return "topi"
    if any(word in text for word in ("slingbag", "shoulder bag", "tas")) or re.search(r"\bbag\b", text):
        return "tas"
    if any(word in text for word in ("cardigan", "knitwear")):
        return "knitwear"
    if any(word in text for word in ("pin button", "accesories", "aksesoris")):
        return "aksesoris"
    if any(word in text for word in ("new article", "tshirt", "t-shirt", "tees", "kaos")):
        return "t-shirt"
    return base or "lainnya"


def preprocess_text(text):
    cleaned = str(text or "")
    for pattern in BRAND_NOISE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    for pattern, replacement in PHRASE_NORMALIZATION:
        cleaned = pattern.sub(replacement, cleaned)
    tokens = re.sub(r"[^a-z0-9]+", " ", cleaned.casefold()).split()
    normalized = [TOKEN_NORMALIZATION.get(token, token) for token in tokens]
    filtered = [token for token in normalized if token not in STOPWORDS]
    return " ".join(filtered or normalized)


def _extract_variation_color(raw):
    variation_name = " ".join((raw.get("variation_name") or "").split()).casefold()
    if variation_name not in ("warna", "color", "motif"):
        return ""
    options = []
    for index in range(1, 8):
        option = " ".join((raw.get(f"variation_option_{index}") or "").split())
        if option and option.casefold() not in SIZE_TOKENS:
            options.append(option)
    return " ".join(options)


def load_catalog(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or [])
        is_ds_schema = (
            "product_id_internal" in fieldnames
            and "category" in fieldnames
            and any(col in fieldnames for col in DS_NAME_COLUMNS)
        )
        is_simple_schema = set(REQUIRED_COLUMNS).issubset(fieldnames)
        if not is_ds_schema and not is_simple_schema:
            raise ValueError(
                "CSV requires product_id/name/category or DS columns "
                "(product_id_internal, product_name_raw, category)"
            )

        catalog = []
        seen = set()
        for line_number, raw in enumerate(reader, start=2):
            if None in raw:
                raise ValueError(f"Invalid CSV row at line {line_number}")

            if is_ds_schema:
                identifier = (raw.get("product_id_internal") or "").strip()
                name = ""
                for col in DS_NAME_COLUMNS:
                    candidate = " ".join((raw.get(col) or "").split())
                    if candidate:
                        name = candidate
                        break
                category = " ".join((raw.get("category") or "").split())
                description_clean = strip_boilerplate(
                    raw.get("description_clean") or raw.get("description") or ""
                )
                row = {
                    "product_id": identifier,
                    "name": name,
                    "category": category,
                    "description_clean": description_clean,
                    "material": " ".join((raw.get("material") or "").split()),
                    "color": " ".join((raw.get("color") or _extract_variation_color(raw)).split()),
                    "pattern": " ".join((raw.get("pattern") or "").split()),
                    "product_type": (
                        " ".join((raw.get("product_type") or "").split()).casefold()
                        or refine_product_type(category, name)
                    ),
                }
            else:
                if any(raw[column] is None for column in REQUIRED_COLUMNS):
                    raise ValueError(f"Invalid CSV row at line {line_number}")
                row = {
                    column: " ".join((raw.get(column) or "").split())
                    for column in ("product_id", *TEXT_COLUMNS, "product_type")
                }
                identifier = row["product_id"] = raw["product_id"].strip()
                if row["description_clean"]:
                    row["description_clean"] = strip_boilerplate(row["description_clean"])

            if not all(row[column] for column in REQUIRED_COLUMNS) or identifier in seen:
                raise ValueError(f"Missing required value or duplicate ID at line {line_number}")
            seen.add(identifier)
            catalog.append(row)

        if not catalog:
            raise ValueError("Catalog must contain at least one product")
        return catalog


def product_type_of(row):
    return (row.get("product_type") or row["category"]).casefold()


def analyze_catalog(catalog):
    counts = Counter(product_type_of(row) for row in catalog)
    ordered = dict(counts.most_common())
    eligible_types = {ptype: count for ptype, count in ordered.items() if count >= 6}
    small_types = {ptype: count for ptype, count in ordered.items() if count < 6}
    max_count = max(counts.values())
    min_count = min(counts.values())
    filled = sum(1 for row in catalog if (row.get("description_clean") or "").strip())
    return {
        "total_products": len(catalog),
        "unique_types": len(ordered),
        "type_distribution": ordered,
        "eligible_types": eligible_types,
        "small_types": small_types,
        "imbalance_ratio": round(max_count / min_count, 2),
        "clean_description_filled": filled,
        "clean_description_empty": len(catalog) - filled,
    }


class Recommender:
    def __init__(self, catalog, configuration, holdout=()):
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"Unknown configuration: {configuration}")
        settings = CONFIGURATIONS[configuration]
        self.ids = [row["product_id"] for row in catalog]
        self.index = {key: offset for offset, key in enumerate(self.ids)}
        self.product_types = [product_type_of(row) for row in catalog]

        name_weight = settings["name_weight"]
        documents = []
        for row in catalog:
            parts = [row["name"]] * name_weight + [
                row[column] for column in TEXT_COLUMNS if column != "name"
            ]
            documents.append(preprocess_text(" ".join(parts)))

        training_documents = [doc for key, doc in zip(self.ids, documents) if key not in holdout]
        if not training_documents:
            raise ValueError("Evaluation requires at least one catalog row outside the holdout")

        vectorizer = TfidfVectorizer(
            ngram_range=settings["ngram_range"],
            sublinear_tf=settings["sublinear_tf"],
        )
        vectorizer.fit(training_documents)
        self.matrix = vectorizer.transform(documents)
        similarity_matrix = cosine_similarity(self.matrix)
        self._rankings = {}
        for query_index, product_id in enumerate(self.ids):
            scores = similarity_matrix[query_index]
            query_type = self.product_types[query_index]
            candidates = [
                (identifier, round(float(score), 12))
                for identifier, candidate_type, score in zip(self.ids, self.product_types, scores)
                if identifier != product_id and candidate_type == query_type and score > 0
            ]
            candidates.sort(key=lambda item: (-item[1], item[0]))
            self._rankings[product_id] = tuple(identifier for identifier, _ in candidates)

    def recommend(self, product_id, limit):
        if product_id not in self._rankings:
            raise KeyError(product_id)
        if limit <= 0:
            return []
        return list(self._rankings[product_id][:limit])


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
    scores_at_3 = dict.fromkeys(CONFIGURATIONS)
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
                per_query_p3 = []
                for query, relevant in eligible.items():
                    ranked = engine.recommend(query, 5)
                    per_query_scores[configuration][query] = (
                        len(relevant.intersection(ranked)) / 5
                    )
                    per_query_p3.append(len(relevant.intersection(ranked[:3])) / 3)
                scores[configuration] = round(
                    sum(per_query_scores[configuration].values()) / len(eligible), 4
                )
                scores_at_3[configuration] = round(
                    sum(per_query_p3) / len(eligible), 4
                )
            for query in excluded:
                excluded_details[query]["matched"][configuration] = len(
                    labels[query].intersection(engine.recommend(query, 5))
                )

    return {
        "query_count": len(eligible),
        "precision_at_5": scores,
        "precision_at_3": scores_at_3,
        "per_query_precision_at_5": per_query_scores,
        "excluded_queries": excluded,
        "excluded_details": excluded_details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare recommendation configurations on labeled queries.")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog.demo.csv")
    parser.add_argument("--labels", type=Path, default=ROOT / "relevance.demo.json")
    parser.add_argument("--inspect", action="store_true", help="Inspect catalog class balance and description stats.")
    args = parser.parse_args()
    catalog = load_catalog(args.catalog)
    if args.inspect:
        print(json.dumps(analyze_catalog(catalog), indent=2))
    else:
        print(json.dumps(evaluate(catalog, load_labels(args.labels, catalog)), indent=2))
