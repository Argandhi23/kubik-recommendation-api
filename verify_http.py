import argparse
from http import HTTPStatus
import json
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import urlopen


def verify(base_url, timeout=45):
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --base-url (must be http/https): {base_url!r}")

    def decode_json_safe(raw_bytes):
        text = raw_bytes.decode("utf-8", errors="replace")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text[:200]}

    def request(path):
        try:
            with urlopen(base_url + path, timeout=timeout) as response:
                return response.status, decode_json_safe(response.read())
        except HTTPError as error:
            with error:
                return error.code, decode_json_safe(error.read())

    def check(path, expected_status, check_body):
        status, body = request(path)
        if status != expected_status or not check_body(body):
            raise AssertionError(f"{path}: status {status}, body {body!r}")
        print(f"Lulus {status} {path}")

    check("/health", HTTPStatus.OK, lambda body: body == {"status": "ok"})
    prefix = "/v1/recommendations/"
    for product_id, limit, expected_count, exact in (
        ("M0008", 5, 0, []),
        ("M0060", 5, 3, None),
        ("M0001", 5, 5, None),
        ("M0024", 5, 5, None),
        ("M0149", 5, 5, None),
        ("M0216", 5, 5, None),
        ("M0223", 5, 5, None),
        ("M0024", 2, 2, None),
    ):
        def matches(body, expected_id=product_id, count=expected_count, exact_ids=exact):
            ids = body.get("recommendations")
            return (body.get("product_id") == expected_id and isinstance(ids, list)
                    and len(ids) == count and len(set(ids)) == count
                    and expected_id not in ids and (exact_ids is None or ids == exact_ids))

        check(f"{prefix}{product_id}?limit={limit}", HTTPStatus.OK, matches)

    for missing_id in ("UNKNOWN", "M0104", "M0109", "M0148", "M0172", "M0213"):
        check(prefix + missing_id, HTTPStatus.NOT_FOUND,
              lambda body: body.get("detail") == "PRODUCT_NOT_FOUND")

    check(prefix + "M0024?limit=0", HTTPStatus.UNPROCESSABLE_ENTITY,
          lambda body: any(item.get("loc") == ["query", "limit"] for item in body.get("detail", [])))
    check(prefix + "M0024?limit=6", HTTPStatus.UNPROCESSABLE_ENTITY,
          lambda body: any(item.get("loc") == ["query", "limit"] for item in body.get("detail", [])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uji API rekomendasi Kubik Society (katalog DS).")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()
    verify(args.base_url.rstrip("/"), timeout=args.timeout)
