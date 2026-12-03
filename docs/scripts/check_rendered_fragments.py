"""Check in-article section links after Markdown and locale processing."""

from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


class ArticleLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids: set[str] = set()
        self.links: set[str] = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        href = attrs.get("href")
        if tag == "a" and href and "#" in href:
            self.links.add(href)


def broken_fragments(site_dir: Path, site_url: str) -> list[str]:
    site_dir = site_dir.resolve()
    origin = urlsplit(site_url)
    pages = list(site_dir.rglob("index.html"))

    @lru_cache(maxsize=None)
    def parsed(path):
        parser = ArticleLinks()
        page = path.read_text(encoding="utf-8")
        # Navigation contains thousands of links shared by every page. Check the
        # document content, including translated inline links and tables of contents.
        start = page.find("<article ")
        end = page.find("</article>", start)
        if start != -1 and end != -1:
            parser.feed(page[start:end])
        return parser

    failures = []
    for page in pages:
        url = "/" + page.relative_to(site_dir).as_posix().removesuffix("index.html")
        for href in sorted(parsed(page).links):
            target = urlsplit(urljoin(site_url.rstrip("/") + url, href))
            if not target.fragment or target.netloc != origin.netloc or target.scheme not in ("https", "http"):
                continue
            local = (site_dir / unquote(target.path).lstrip("/")).resolve()
            if not local.is_relative_to(site_dir):
                failures.append(f"{url} links outside the site: {href}")
                continue
            if local.is_dir():
                local /= "index.html"
            if local.suffix != ".html" or not local.is_file():
                continue
            identifier = unquote(target.fragment)
            if identifier in parsed(local).ids:
                continue
            # Some links intentionally refer to a control outside the article.
            if f'id="{identifier}"' in local.read_text(encoding="utf-8"):
                continue
            failures.append(f"{url} links to missing section {href}")
    return failures
