import argparse
from http import HTTPStatus
import json
from urllib.error import HTTPError
from urllib.request import urlopen


def verify(base_url):
    def request(path):
        try:
            with urlopen(base_url + path, timeout=5) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            with error:
                return error.code, json.load(error)

    def check(path, expected_status, check_body):
        status, body = request(path)
        if status != expected_status or not check_body(body):
            raise AssertionError(f"{path}: status {status}, body {body!r}")
        print(f"Lulus {status} {path}")

    check("/health", HTTPStatus.OK, lambda body: body == {"status": "ok"})
    prefix = "/v1/recommendations/"
    for product_id, limit, expected_count, exact in (
        ("52317562154", 5, 0, []),
        ("29041281204", 5, 1, ["43056773899"]),
        ("45014939682", 5, 5, None),
        ("45014939682", 2, 2, None),
    ):
        def matches(body):
            ids = body.get("recommendations")
            return (body.get("product_id") == product_id and isinstance(ids, list)
                    and len(ids) == expected_count and len(set(ids)) == expected_count
                    and product_id not in ids and (exact is None or ids == exact))

        check(f"{prefix}{product_id}?limit={limit}", HTTPStatus.OK, matches)
    check(prefix + "UNKNOWN", HTTPStatus.NOT_FOUND,
          lambda body: body.get("detail") == "PRODUCT_NOT_FOUND")
    check(prefix + "45014939682?limit=6", HTTPStatus.UNPROCESSABLE_ENTITY,
          lambda body: any(item.get("loc") == ["query", "limit"] for item in body.get("detail", [])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uji API rekomendasi dengan katalog Shopee.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    verify(args.base_url.rstrip("/"))

