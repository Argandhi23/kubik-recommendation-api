import json

from recommender import ROOT, Recommender, load_catalog


def build_payload(catalog, configuration="unigram-bigram-tuned"):
    model = Recommender(catalog, configuration)
    return {
        row["product_id"]: {
            "name": row["name"],
            "type": row.get("product_type") or row["category"],
            "recommendations": model.recommend(row["product_id"], 5),
        }
        for row in catalog
    }


def render_preview(products):
    payload = json.dumps(products, ensure_ascii=False).replace("<", r"\u003c")
    return TEMPLATE.replace("__PRODUCT_DATA__", payload, 1)


TEMPLATE = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Uji Rekomendasi · Kubik Society</title>
<style>
:root { color-scheme: light; font-family: "DM Sans", Arial, sans-serif; color: #252721; background: #f5f3ed; }
* { box-sizing: border-box; }
body { margin: 0; }
main { max-width: 760px; margin: 0 auto; padding: clamp(24px, 6vw, 72px) 20px; }
h1 { font-size: clamp(2rem, 6vw, 3.3rem); margin: 0 0 12px; letter-spacing: -.05em; }
p { line-height: 1.55; }
header p { color: #535749; margin: 0 0 28px; }
section { border: 1px solid #d9d9cd; border-radius: 14px; background: #fffefa; padding: 20px; margin: 16px 0; }
label { display: block; font-weight: bold; margin-bottom: 8px; }
select { width: 100%; min-height: 44px; border: 1px solid #747865; padding: 8px; border-radius: 7px; font: inherit; }
h2 { font-size: 1.27rem; margin: 0 0 10px; }
ol { margin: 0; padding-left: 23px; }
li { line-height: 1.45; padding: 8px 0; }
#status { margin: 12px 0 0; color: #535749; }
[hidden] { display: none; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Uji Rekomendasi Produk</h1>
    <p>Kubik Society · Hasil mesin rekomendasi Python (unigram-bigram-tuned) pada katalog master DS terbaru (210 produk unik, ID stabil M0001–M0215 tanpa 5 duplikat pensiun). Halaman uji ini berjalan offline.</p>
  </header>
  <section>
    <label for="product">Pilih produk</label>
    <select id="product"></select>
    <p id="status" role="status"></p>
  </section>
  <section id="related" aria-labelledby="related-title" hidden>
    <h2 id="related-title">Produk Serupa</h2>
    <ol id="recommendations"></ol>
  </section>
</main>
<script id="catalog" type="application/json">__PRODUCT_DATA__</script>
<script>
const products = JSON.parse(document.getElementById("catalog").textContent);
const select = document.getElementById("product");
const related = document.getElementById("related");
const list = document.getElementById("recommendations");
const status = document.getElementById("status");

const examples = [
  ["M0024", "M0024 · Kemeja Flanel Shadow Plaid (5 saran)"],
  ["M0001", "M0001 · Jaket Flanel Combination Leather (5 saran jaket)"],
  ["M0149", "M0149 · Mini Kanvas Slingbag Cream (5 saran tas)"],
  ["M0060", "M0060 · Eau De Parfum 50ML (3 saran parfum)"],
  ["M0008", "M0008 · Buku Mulai Bisnis (0 saran / kosong)"]
].filter(([id]) => Object.hasOwn(products, id));
const pinned = new Set(examples.map(([id]) => id));
for (const [id, label] of examples) {
  select.append(new Option(label, id));
}
const rest = Object.entries(products)
  .filter(([id]) => !pinned.has(id))
  .sort(([, a], [, b]) => a.name.localeCompare(b.name, "id"));
for (const [id, product] of rest) {
  select.append(new Option(id + " · " + product.name, id));
}

function showRecommendations() {
  const product = products[select.value];
  const ids = product.recommendations;
  list.replaceChildren(...ids.map(id => {
    const item = document.createElement("li");
    item.textContent = id + " · " + products[id].name;
    return item;
  }));
  related.hidden = ids.length === 0;
  status.textContent = ids.length
    ? product.type + " · " + ids.length + " saran"
    : product.type + " · Belum ada produk sejenis yang cocok";
}
select.addEventListener("change", showRecommendations);
showRecommendations();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    source = ROOT / "kubik_society_catalog.csv"
    catalog = load_catalog(source)
    output = ROOT / "Uji-Rekomendasi-Kubik-Society.html"
    output.write_text(render_preview(build_payload(catalog)), encoding="utf-8")
    print(f"Halaman uji dibuat: {output.name} ({len(catalog)} produk dari {source.name})")
