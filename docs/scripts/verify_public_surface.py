from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

from check_rendered_fragments import broken_fragments
from external_docs import (
    load_external_sources,
    load_mkdocs_config,
    match_external_source,
    upstream_edit_url,
)
from public_manifest import load_manifest, resolve_public_docs


def _doc_to_public_path(doc_path: str) -> str:
    path = Path(doc_path)
    if path.name == "index.md":
        if path.parent == Path("."):
            return "/"
        return f"/{path.parent.as_posix()}/"
    return f"/{(path.parent / path.stem).as_posix()}/"


def _localized_path(path: str, locale: str, default_locale: str) -> str:
    if locale == default_locale:
        return path
    if path == "/":
        return f"/{locale}/"
    return f"/{locale}{path}"


def _built_locales(mkdocs_file: Path) -> tuple[list[str], str]:
    config = load_mkdocs_config(mkdocs_file)
    for plugin in config.get("plugins", []):
        if not isinstance(plugin, dict) or "i18n" not in plugin:
            continue
        languages = plugin["i18n"].get("languages", [])
        built = [
            language["locale"]
            for language in languages
            if language.get("build", True) and language.get("locale")
        ]
        default_locale = next(
            (
                language["locale"]
                for language in languages
                if language.get("default") and language.get("locale")
            ),
            built[0] if built else "",
        )
        return built or [default_locale], default_locale
    return [""], ""


def _normalize_location(location: str) -> str:
    parsed = urlparse(location)
    path = parsed.path or "/"
    if not path.startswith("/"):
        path = f"/{path}"
    if path != "/" and not path.endswith("/"):
        path = f"{path}/"
    return path


def _base_location(location: str) -> str:
    return _normalize_location(location.split("#", 1)[0])


def _read_sitemap_paths(site_dir: Path) -> list[str]:
    sitemap = site_dir / "sitemap.xml"
    tree = ET.parse(sitemap)
    root = tree.getroot()
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    return [_normalize_location(node.text or "") for node in root.findall("sm:url/sm:loc", namespace)]


def _read_search_paths(site_dir: Path) -> list[str]:
    search_index = site_dir / "search" / "search_index.json"
    data = json.loads(search_index.read_text(encoding="utf-8"))
    return [
        _base_location(entry.get("location", ""))
        for entry in data.get("docs", [])
        if isinstance(entry, dict) and entry.get("location")
    ]


def _html_path_for_doc(site_dir: Path, doc_path: str) -> Path:
    path = Path(doc_path)
    if path.name == "index.md":
        if path.parent == Path("."):
            return site_dir / "index.html"
        return site_dir / path.parent / "index.html"
    return site_dir / path.parent / path.stem / "index.html"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify that the generated MkDocs site only exposes the strict public docs surface."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("docs/public_docs.yml"),
        help="Path to the public docs manifest.",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=Path("site"),
        help="Path to the generated site directory.",
    )
    parser.add_argument(
        "--mkdocs-file",
        type=Path,
        default=Path("mkdocs.public.yml"),
        help="MkDocs config used to build the public site.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    manifest = load_manifest((repo_root / args.manifest).resolve())
    site_dir = (repo_root / args.site_dir).resolve()
    mkdocs_file = (repo_root / args.mkdocs_file).resolve()
    external_sources = load_external_sources(manifest)
    public_docs = resolve_public_docs(manifest, repo_root / "docs")
    built_locales, default_locale = _built_locales(mkdocs_file)

    base_allowlisted_paths = {_doc_to_public_path(doc_path) for doc_path in public_docs}
    allowlisted_paths = {
        _localized_path(path, locale, default_locale)
        for path in base_allowlisted_paths
        for locale in built_locales
    }
    excluded_prefixes = tuple(
        f"/{prefix.strip('/')}/" for prefix in manifest.get("excluded_prefixes", [])
    )
    expected_page_count = int(
        manifest.get("expected_page_count", len(base_allowlisted_paths))
    ) * len(built_locales)

    sitemap_paths = _read_sitemap_paths(site_dir)
    search_paths = _read_search_paths(site_dir)

    failures = broken_fragments(site_dir, load_mkdocs_config(mkdocs_file)["site_url"])

    unexpected_sitemap = sorted({path for path in sitemap_paths if path not in allowlisted_paths})
    if unexpected_sitemap:
        failures.append(
            "Unexpected sitemap paths: " + ", ".join(unexpected_sitemap[:10])
        )

    unexpected_search = sorted({path for path in search_paths if path not in allowlisted_paths})
    if unexpected_search:
        failures.append(
            "Unexpected search index paths: " + ", ".join(unexpected_search[:10])
        )

    leaked_prefixes = sorted(
        {
            path
            for path in set(sitemap_paths + search_paths)
            if any(path.startswith(prefix) for prefix in excluded_prefixes)
        }
    )
    if leaked_prefixes:
        failures.append(
            "Excluded families leaked into the public site: " + ", ".join(leaked_prefixes[:10])
        )

    sitemap_unique = set(sitemap_paths)
    search_unique = set(search_paths)
    if len(sitemap_unique) != expected_page_count:
        failures.append(
            f"Expected {expected_page_count} sitemap pages, found {len(sitemap_unique)}."
        )
    if len(search_unique) != expected_page_count:
        failures.append(
            f"Expected {expected_page_count} search-index pages, found {len(search_unique)}."
        )

    for doc_path in public_docs:
        relative_path = Path(doc_path)
        external_source = match_external_source(relative_path, external_sources)
        if external_source is None:
            continue

        for locale in built_locales:
            root = site_dir if locale == default_locale else site_dir / locale
            html_path = _html_path_for_doc(root, doc_path)
            if not html_path.exists():
                failures.append(f"Missing rendered HTML for {locale} external docs page: {doc_path}")
                continue

            html = html_path.read_text(encoding="utf-8")
            marker = (f"{external_source.label} 문서의 한국어판입니다." if locale == "ko"
                      else f"This page is part of {external_source.label}")
            if marker not in html:
                failures.append(f"Missing source banner on {locale} external docs page: {doc_path}")
            if external_source.repo_url not in html:
                failures.append(f"Missing source repository link on {locale} external docs page: {doc_path}")
            if upstream_edit_url(relative_path, external_source) not in html:
                failures.append(f"Missing upstream edit link on {locale} external docs page: {doc_path}")

    if failures:
        print("Public docs surface verification failed:")
        for failure in failures:
            print(f" - {failure}")
        return 1

    print(
        "Verified strict public docs surface: "
        f"{len(sitemap_unique)} sitemap pages and {len(search_unique)} search-index pages."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
