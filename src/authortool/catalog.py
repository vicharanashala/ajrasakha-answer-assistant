"""Read-only view of the PoP catalog: eligibility gates and a GET-only API client.

Each gate is counted. Documents that fail a gate are either hidden or shown as provisional,
depending on the policy setting.
"""
from __future__ import annotations

import json
import re
import ssl
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

ENGLISH = {"eng", "en", "english"}
UNIQUE_ID = re.compile(r"^[0-9a-f]{24}$")
TIERS = {"state": "state", "central": "central", "district": "district"}


@dataclass(frozen=True)
class Policy:
    name: str
    require_verified: bool
    require_active: bool
    require_year: bool
    require_scope: bool


STRICT = Policy("strict", True, True, True, True)
PROVISIONAL = Policy("provisional", False, False, False, False)
POLICIES = {p.name: p for p in (STRICT, PROVISIONAL)}

# Order of the funnel report. Each gate is applied to what survived the previous ones.
GATES = ("english", "pdf", "sha256", "verified", "active", "year", "scope")


def load_snapshot(path: Path) -> list[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Catalog snapshot must be a list of unique PoP documents")
    return records


def tier_of(record: dict) -> str | None:
    return TIERS.get(str(record.get("advisory_scope") or "").casefold())


def passes(record: dict, gate: str) -> bool:
    if gate == "english":
        return str(record.get("language", "")).casefold() in ENGLISH
    if gate == "pdf":
        return str(record.get("format_original", "")).casefold() == "pdf"
    if gate == "sha256":
        return bool(re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")).lower()))
    if gate == "verified":
        return record.get("verification_status") == "Verified"
    if gate == "active":
        return record.get("document_status") == "Active"
    if gate == "year":
        return isinstance(record.get("year_of_release"), int)
    if gate == "scope":
        return tier_of(record) is not None
    raise ValueError(gate)


def failures(record: dict, policy: Policy) -> list[str]:
    needed = ["english", "pdf", "sha256"]
    if policy.require_verified:
        needed.append("verified")
    if policy.require_active:
        needed.append("active")
    if policy.require_year:
        needed.append("year")
    if policy.require_scope:
        needed.append("scope")
    return [gate for gate in needed if not passes(record, gate)]


def report(records: list[dict]) -> dict:
    """Funnel and per-policy counts. `by_first_failure` explains every excluded document once."""
    survivors = records
    funnel = [{"gate": "all", "remaining": len(records)}]
    for gate in GATES:
        survivors = [r for r in survivors if passes(r, gate)]
        funnel.append({"gate": gate, "remaining": len(survivors)})
    out = {"total": len(records), "funnel": funnel, "policies": {}}
    for policy in POLICIES.values():
        reasons = Counter()
        eligible = 0
        for record in records:
            failed = failures(record, policy)
            if failed:
                reasons[failed[0]] += 1
            else:
                eligible += 1
        out["policies"][policy.name] = {"eligible": eligible, "by_first_failure": dict(reasons)}
    out["scope_counts"] = dict(Counter(str(r.get("advisory_scope")) for r in records))
    out["language_counts"] = dict(Counter(str(r.get("language")) for r in records).most_common(10))
    return out


# --- read-only API client -------------------------------------------------------------------

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Redirect refused: the service key must not follow redirects")


class PopClient:
    """GET-only client for the existing PoP dashboard API. It has no mutation methods."""

    MAX_JSON = 8 * 1024 * 1024
    MAX_FILE = 150 * 1024 * 1024

    def __init__(self, base_url: str, service_key: str = ""):
        parsed = urlsplit(base_url.rstrip("/"))
        if parsed.scheme != "https" or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            raise ValueError("PoP base URL must be an HTTPS origin without a path")
        self.base = base_url.rstrip("/")
        self.key = service_key
        self.opener = build_opener(HTTPSHandler(context=ssl.create_default_context()), _NoRedirect())

    def _get(self, path: str, params: dict | None = None, limit: int = MAX_JSON) -> bytes:
        if not path.startswith("/dashboard/") or ".." in path or "?" in path:
            raise ValueError("Only /dashboard/ read routes are allowed")
        url = self.base + path + ("?" + urlencode(params) if params else "")
        headers = {"Accept": "application/octet-stream" if limit > self.MAX_JSON else "application/json"}
        if self.key:
            headers["X-Service-Key"] = self.key
        try:
            with self.opener.open(Request(url, headers=headers, method="GET"), timeout=30) as response:
                data = response.read(limit + 1)
        except HTTPError as error:
            raise ValueError(f"PoP API returned HTTP {error.code} for {path}") from None
        except URLError as error:
            raise ValueError(f"PoP API unavailable for {path}: {error.reason}") from None
        if len(data) > limit:
            raise ValueError("PoP response exceeds the size limit")
        return data

    def _json(self, path: str, params: dict | None = None):
        return json.loads(self._get(path, params))

    def unique_documents(self, page_size: int = 100):
        page, seen = 1, 0
        while True:
            result = self._json("/dashboard/unique-documents", {"page": page, "page_size": page_size})
            items = result["items"]
            yield from items
            seen += len(items)
            if seen >= result["total"] or not items:
                return
            page += 1

    def placements(self, unique_id: str) -> list[dict]:
        if not UNIQUE_ID.fullmatch(unique_id):
            raise ValueError("Expected the 24-character unique-document id")
        result = self._json(f"/dashboard/unique-documents/{quote(unique_id, safe='')}/placements")
        return result if isinstance(result, list) else result["items"]

    def original(self, unique_id: str) -> bytes:
        if not UNIQUE_ID.fullmatch(unique_id):
            raise ValueError("Expected the 24-character unique-document id")
        return self._get(f"/dashboard/unique-documents/{quote(unique_id, safe='')}/original/download",
                         limit=self.MAX_FILE)
