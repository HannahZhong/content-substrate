"""
OneNote Fetcher — pull pages from a personal Microsoft account via Graph API.

Authenticates with MSAL using the OAuth2 device-code flow (no redirect URI /
localhost server needed — you paste a code into a browser once, and the token
is cached to disk for silent re-runs).

Downloads every OneNote page you can access, saving:
  - input/onenote/pages/<page_id>.html   (raw page content HTML)
  - input/onenote/manifest.json          (metadata: title, timestamps, notebook/section)

The saved output is consumed by onenote_parser.py, which converts each page
into a pipeline-compatible chunk.

Setup (one-time, ~5 min) — see docstring in `main()` below for the exact
Azure app-registration steps and required env vars.

Usage:
  python -m pipelines.reflection_sessions.onenote_fetcher
  python -m pipelines.reflection_sessions.onenote_fetcher --out input/onenote
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import requests

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

GRAPH_ROOT = "https://graph.microsoft.com/v1.0"

# Personal (outlook.com / hotmail / live.com) accounts live under "consumers".
# Use "common" if you ever need to support work/school accounts too.
DEFAULT_AUTHORITY = "https://login.microsoftonline.com/consumers"

# Delegated permission: read the signed-in user's OneNote notebooks.
SCOPES = ["Notes.Read"]

DEFAULT_OUT_DIR = Path("input/onenote")
TOKEN_CACHE_PATH = Path(".onenote_token_cache.json")


# ─── Authentication ────────────────────────────────────────────────────────────

def _load_token_cache():
    from msal import SerializableTokenCache

    cache = SerializableTokenCache()
    if TOKEN_CACHE_PATH.exists():
        cache.deserialize(TOKEN_CACHE_PATH.read_text(encoding="utf-8"))
    return cache


def _save_token_cache(cache) -> None:
    if cache.has_state_changed:
        TOKEN_CACHE_PATH.write_text(cache.serialize(), encoding="utf-8")


def acquire_token(
    client_id: Optional[str] = None,
    authority: str = DEFAULT_AUTHORITY,
) -> str:
    """
    Return a Graph access token, using a cached refresh token when possible.
    Falls back to interactive device-code flow on first run.
    """
    from msal import PublicClientApplication

    client_id = client_id or os.getenv("ONENOTE_CLIENT_ID")
    if not client_id:
        raise ValueError(
            "ONENOTE_CLIENT_ID not set. Register an Azure app (see --help) "
            "and export its Application (client) ID as ONENOTE_CLIENT_ID."
        )

    cache = _load_token_cache()
    app = PublicClientApplication(
        client_id=client_id,
        authority=authority,
        token_cache=cache,
    )

    # 1. Try silent (cached) token first.
    result = None
    accounts = app.get_accounts()
    if accounts:
        result = app.acquire_token_silent(SCOPES, account=accounts[0])
        if result and "access_token" in result:
            logger.info("Reusing cached credentials (silent auth).")
            _save_token_cache(cache)
            return result["access_token"]

    # 2. Interactive device-code flow.
    flow = app.initiate_device_flow(scopes=SCOPES)
    if "user_code" not in flow:
        raise RuntimeError(f"Failed to start device flow: {json.dumps(flow, indent=2)}")

    print("\n" + "=" * 70)
    print("MICROSOFT SIGN-IN REQUIRED")
    print("=" * 70)
    print(flow["message"])  # e.g. "go to https://microsoft.com/devicelogin and enter CODE"
    print("=" * 70 + "\n")

    result = app.acquire_token_by_device_flow(flow)  # blocks until you finish

    if "access_token" not in result:
        raise RuntimeError(
            f"Authentication failed: {result.get('error')} - "
            f"{result.get('error_description')}"
        )

    _save_token_cache(cache)
    logger.info("Authentication successful.")
    return result["access_token"]


# ─── Graph API helpers ───────────────────────────────────────────────────────

def _graph_get(url: str, token: str, is_json: bool = True):
    """GET with bearer auth + basic 429 (throttling) retry."""
    headers = {"Authorization": f"Bearer {token}"}

    for attempt in range(5):
        resp = requests.get(url, headers=headers, timeout=60)

        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 5))
            logger.warning(f"Throttled (429). Waiting {retry_after}s...")
            time.sleep(retry_after)
            continue

        resp.raise_for_status()
        return resp.json() if is_json else resp.text

    raise RuntimeError(f"Repeatedly throttled fetching {url}")


def list_sections(token: str) -> list[dict]:
    """
    List all OneNote sections with their parent notebook name, paginated.
    """
    url = (
        f"{GRAPH_ROOT}/me/onenote/sections"
        "?$select=id,displayName"
        "&$expand=parentNotebook($select=displayName)"
        "&$top=100"
    )

    sections: list[dict] = []
    while url:
        data = _graph_get(url, token)
        sections.extend(data.get("value", []))
        url = data.get("@odata.nextLink")

    logger.info(f"Listed {len(sections)} sections.")
    return sections


def list_pages(token: str) -> list[dict]:
    """
    List all OneNote pages with metadata (oldest first).

    NOTE: the global /me/onenote/pages endpoint fails with error 20266 when an
    account has many sections. Per Microsoft's guidance we enumerate sections
    and fetch pages one section at a time, attaching notebook/section names so
    downstream code sees the same shape as before (parentNotebook/parentSection).
    """
    sections = list_sections(token)

    pages: list[dict] = []
    skipped_sections: list[str] = []
    for section in sections:
        section_id = section["id"]
        section_name = section.get("displayName", "")
        notebook_name = (section.get("parentNotebook") or {}).get("displayName", "")

        url = (
            f"{GRAPH_ROOT}/me/onenote/sections/{section_id}/pages"
            "?$select=id,title,createdDateTime,lastModifiedDateTime"
            "&$top=100"
        )

        try:
            while url:
                data = _graph_get(url, token)
                for page in data.get("value", []):
                    # Attach parent metadata ourselves (the per-section endpoint
                    # doesn't expand it, but we already know both names here).
                    page["parentSection"] = {"displayName": section_name}
                    page["parentNotebook"] = {"displayName": notebook_name}
                    pages.append(page)
                url = data.get("@odata.nextLink")
        except requests.exceptions.HTTPError as e:
            # Encrypted/locked sections (error 20185) return 403 and cannot be
            # read via Graph. Skip them and keep going rather than aborting.
            status = e.response.status_code if e.response is not None else "?"
            logger.warning(
                f"Skipping section '{section_name}' (notebook '{notebook_name}'): "
                f"HTTP {status} — likely encrypted/inaccessible."
            )
            skipped_sections.append(section_name)
            continue

        logger.info(f"Listed {len(pages)} pages so far "
                    f"(through section '{section_name}')...")

    if skipped_sections:
        logger.warning(
            f"Skipped {len(skipped_sections)} inaccessible section(s): "
            f"{', '.join(skipped_sections)}"
        )

    # Oldest first — matches the pipeline's chronological expectation.
    pages.sort(key=lambda p: p.get("createdDateTime", ""))
    return pages


def fetch_page_content(page_id: str, token: str) -> str:
    """Fetch a single page's HTML content."""
    url = f"{GRAPH_ROOT}/me/onenote/pages/{page_id}/content"
    return _graph_get(url, token, is_json=False)


# ─── Selection / filtering ─────────────────────────────────────────────────────

def _nb_name(page: dict) -> str:
    return (page.get("parentNotebook") or {}).get("displayName", "") or "(no notebook)"


def _sec_name(page: dict) -> str:
    return (page.get("parentSection") or {}).get("displayName", "") or "(no section)"


def print_page_summary(pages: list[dict]) -> None:
    """Print a notebook > section tree with page counts (for --list)."""
    from collections import defaultdict, Counter

    tree: dict[str, Counter] = defaultdict(Counter)
    for p in pages:
        tree[_nb_name(p)][_sec_name(p)] += 1

    print("\n" + "=" * 70)
    print(f"ONENOTE CONTENTS  ({len(pages)} pages total)")
    print("=" * 70)
    for nb in sorted(tree):
        total = sum(tree[nb].values())
        print(f"\n[Notebook] {nb}  ({total} pages)")
        for sec in sorted(tree[nb]):
            print(f"    - {sec}: {tree[nb][sec]} pages")
    print("\n" + "=" * 70)
    print("TWO WAYS TO PICK WHAT TO PULL:")
    print()
    print("A) By whole section / notebook / date (fast):")
    print('     --section "2019年日记"                  (one section)')
    print('     --notebook "Hannah\'s Notebook" --since 2019-01-01 --until 2021-12-31')
    print("   Filters combine (AND). --notebook/--section may be repeated.")
    print()
    print("B) Hand-pick individual pages by title:")
    print(f"     1. Open the catalog just written: {DEFAULT_OUT_DIR / CATALOG_NAME}")
    print("     2. Put a mark (e.g. x) in the KEEP column for pages you want; save.")
    print("     3. Run:  python -m pipelines.reflection_sessions.onenote_fetcher --select")
    print("=" * 70 + "\n")


def filter_pages(
    pages: list[dict],
    notebooks: Optional[list[str]] = None,
    sections: Optional[list[str]] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> list[dict]:
    """
    Filter the page list before downloading content.

    - notebooks / sections: case-insensitive substring match; a page is kept
      if it matches ANY provided name (repeatable). Both lists AND together.
    - since / until: YYYY-MM-DD bounds compared against page creation date
      (inclusive).
    """
    def norm(s: str) -> str:
        return (s or "").strip().lower()

    nb_terms = [norm(x) for x in notebooks] if notebooks else None
    sec_terms = [norm(x) for x in sections] if sections else None

    out = []
    for p in pages:
        if nb_terms and not any(t in norm(_nb_name(p)) for t in nb_terms):
            continue
        if sec_terms and not any(t in norm(_sec_name(p)) for t in sec_terms):
            continue

        created_date = (p.get("createdDateTime") or "")[:10]
        if since and created_date and created_date < since:
            continue
        if until and created_date and created_date > until:
            continue

        out.append(p)

    return out


# ─── Catalog (per-page selection) ──────────────────────────────────────────────

CATALOG_NAME = "catalog.tsv"
PAGE_INDEX_NAME = "_pages_index.json"


def _clean_cell(text: str) -> str:
    """Make a value safe for a single TSV cell."""
    return (text or "").replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()


def write_catalog(pages: list[dict], out_dir: Path) -> Path:
    """
    Write an editable, one-row-per-page catalog so the user can hand-pick pages.

    Also caches full page metadata to PAGE_INDEX_NAME so `--select` can download
    without re-enumerating everything.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog_path = out_dir / CATALOG_NAME
    lines = [
        "# HOW TO PICK PAGES:",
        "#   Put any mark (e.g. x) in the KEEP column for pages you want, save this",
        "#   file, then run:  python -m pipelines.reflection_sessions.onenote_fetcher --select",
        "#   Lines starting with # are ignored. Do NOT edit the page_id column.",
        "keep\tdate\tnotebook\tsection\ttitle\tpage_id",
    ]
    for p in pages:
        date = (p.get("createdDateTime") or "")[:10]
        lines.append("\t".join([
            "",  # keep column — user fills this in
            date,
            _clean_cell(_nb_name(p)),
            _clean_cell(_sec_name(p)),
            _clean_cell(p.get("title") or "(untitled)"),
            p["id"],
        ]))

    catalog_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    index_path = out_dir / PAGE_INDEX_NAME
    index_path.write_text(
        json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(f"Wrote catalog of {len(pages)} pages to {catalog_path}")
    return catalog_path


def load_selected_ids(catalog_path: Path) -> set[str]:
    """Read a catalog.tsv and return the set of page ids marked in KEEP."""
    selected: set[str] = set()
    for raw in catalog_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cols = raw.split("\t")
        if len(cols) < 6 or cols[0].strip().lower() in ("keep", ""):
            continue
        selected.add(cols[-1].strip())
    return selected


# ─── Orchestration ─────────────────────────────────────────────────────────────

def _download_pages(pages: list[dict], out_dir: Path, token: str) -> Path:
    """Download HTML content for the given pages and write manifest.json."""
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for i, page in enumerate(pages):
        page_id = page["id"]
        title = page.get("title") or "(untitled)"

        try:
            html = fetch_page_content(page_id, token)
        except Exception as e:
            logger.error(f"Failed to fetch content for '{title}' ({page_id}): {e}")
            continue

        # Filesystem-safe filename derived from the opaque page id.
        safe_id = page_id.replace("!", "_").replace("/", "_")
        html_path = pages_dir / f"{safe_id}.html"
        html_path.write_text(html, encoding="utf-8")

        manifest.append({
            "id": page_id,
            "title": title,
            "created": page.get("createdDateTime"),
            "modified": page.get("lastModifiedDateTime"),
            "notebook": (page.get("parentNotebook") or {}).get("displayName", ""),
            "section": (page.get("parentSection") or {}).get("displayName", ""),
            "html_file": str(html_path.relative_to(out_dir)),
        })

        if (i + 1) % 10 == 0 or (i + 1) == len(pages):
            logger.info(f"Downloaded {i + 1}/{len(pages)} pages")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"Saved manifest with {len(manifest)} pages to {manifest_path}")
    return manifest_path


def fetch_all(
    out_dir: Path = DEFAULT_OUT_DIR,
    client_id: Optional[str] = None,
    authority: str = DEFAULT_AUTHORITY,
    notebooks: Optional[list[str]] = None,
    sections: Optional[list[str]] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    list_only: bool = False,
    select: bool = False,
) -> Optional[Path]:
    """
    Pull selected OneNote pages → save HTML + manifest.json to out_dir.

    Modes:
      - list_only: print the notebook/section tree, write an editable catalog of
        every page (with titles), then exit without downloading content.
      - select: download only the pages marked in the catalog's KEEP column
        (uses the cached page index from the last --list run).
      - otherwise: download all pages, optionally narrowed by
        notebook/section/date filters.
    """
    token = acquire_token(client_id=client_id, authority=authority)

    # --select reuses the cached page index; no need to re-enumerate.
    if select:
        catalog_path = out_dir / CATALOG_NAME
        index_path = out_dir / PAGE_INDEX_NAME
        if not catalog_path.exists() or not index_path.exists():
            logger.error(
                f"Missing {catalog_path} or {index_path}. Run --list first, "
                f"mark pages in the KEEP column, then re-run --select."
            )
            return None

        selected_ids = load_selected_ids(catalog_path)
        if not selected_ids:
            logger.warning(
                f"No pages marked in {catalog_path}. Put a mark (e.g. x) in the "
                f"KEEP column for the pages you want, save, then re-run --select."
            )
            return None

        all_pages = json.loads(index_path.read_text(encoding="utf-8"))
        pages = [p for p in all_pages if p["id"] in selected_ids]
        logger.info(f"Selected {len(pages)} of {len(all_pages)} catalogued pages.")
        return _download_pages(pages, out_dir, token)

    pages = list_pages(token)
    logger.info(f"Found {len(pages)} pages total.")

    if list_only:
        print_page_summary(pages)
        write_catalog(pages, out_dir)
        return None

    if notebooks or sections or since or until:
        selected = filter_pages(pages, notebooks, sections, since, until)
        logger.info(
            f"Filtered {len(pages)} → {len(selected)} pages "
            f"(notebooks={notebooks}, sections={sections}, "
            f"since={since}, until={until})"
        )
        pages = selected

    if not pages:
        logger.warning("No pages matched the selection. Nothing to download.")
        return None

    return _download_pages(pages, out_dir, token)


def main():
    parser = argparse.ArgumentParser(
        description="Fetch OneNote pages via Microsoft Graph (personal account).",
        epilog=(
            "ONE-TIME AZURE SETUP:\n"
            "  1. Go to https://entra.microsoft.com  → Applications → App registrations → New registration.\n"
            "  2. Name it anything (e.g. 'onenote-reader').\n"
            "     Supported account types: 'Personal Microsoft accounts only'.\n"
            "     Leave Redirect URI blank. Click Register.\n"
            "  3. Copy the 'Application (client) ID' → export ONENOTE_CLIENT_ID=<that id>\n"
            "     (or add it to your .env file).\n"
            "  4. Under 'Authentication' → 'Advanced settings' → set\n"
            "     'Allow public client flows' = YES. Save.\n"
            "  5. Under 'API permissions' → Add a permission → Microsoft Graph →\n"
            "     Delegated → Notes.Read → Add. (Consent is granted at sign-in.)\n"
            "  6. Run this script; a browser code prompt appears the first time only.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR),
                        help=f"Output directory (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--client-id", default=None,
                        help="Azure app client ID (overrides ONENOTE_CLIENT_ID env var)")
    parser.add_argument("--authority", default=DEFAULT_AUTHORITY,
                        help="MSAL authority URL (use .../common for work accounts)")
    parser.add_argument("--list", action="store_true", dest="list_only",
                        help="List notebooks/sections with page counts AND write an "
                             "editable per-page catalog (catalog.tsv), then exit "
                             "(no content downloaded)")
    parser.add_argument("--select", action="store_true",
                        help="Download only the pages marked in catalog.tsv's KEEP "
                             "column (run --list first to generate the catalog)")
    parser.add_argument("--notebook", action="append", default=None, metavar="NAME",
                        help="Only pull pages from notebooks matching NAME "
                             "(case-insensitive substring; repeatable)")
    parser.add_argument("--section", action="append", default=None, metavar="NAME",
                        help="Only pull pages from sections matching NAME "
                             "(case-insensitive substring; repeatable)")
    parser.add_argument("--since", default=None, metavar="YYYY-MM-DD",
                        help="Only pages created on/after this date")
    parser.add_argument("--until", default=None, metavar="YYYY-MM-DD",
                        help="Only pages created on/before this date")
    args = parser.parse_args()

    fetch_all(
        out_dir=Path(args.out),
        client_id=args.client_id,
        authority=args.authority,
        notebooks=args.notebook,
        sections=args.section,
        since=args.since,
        until=args.until,
        list_only=args.list_only,
        select=args.select,
    )


if __name__ == "__main__":
    main()
