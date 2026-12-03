"""Keep translated documentation links usable across locales."""

import re
from html import escape, unescape
from pathlib import Path
from urllib.parse import urlsplit

from markdown.extensions.toc import slugify_unicode, strip_tags

DOCS = Path(__file__).resolve().parents[1]


def on_page_context(context, *, page, config, nav):
    locale, separator, relative = page.file.src_uri.partition("/")
    if not separator or locale not in {"en", "ko"} or not page.edit_url:
        return
    source = Path("locales/ko", relative) if locale == "ko" else Path(relative)
    if not (DOCS / source).is_file():
        # Some full-site pages are staged from an external checkout.
        page.edit_url = None
        return
    page.edit_url = f"{config.repo_url.rstrip('/')}/{config.edit_uri}{source.as_posix()}"


# Markdown's default slugify drops Hangul. Keep its existing IDs (and the
# table of contents) while also accepting fragments written in Korean.
_HEADING = re.compile(r'(<h[1-6]\b[^>]*>)(.*?)(</h[1-6]>)', re.S)


def on_page_content(html, *, page, config, files):
    if not page.file.src_uri.startswith("ko/"):
        return html
    ids = set(re.findall(r'\bid="([^"]+)"', html))

    def with_localized_anchor(match):
        heading = match[2].partition('<a class="headerlink"')[0]
        slug = slugify_unicode(unescape(strip_tags(heading)), "-")
        if not re.search("[가-힣]", slug) or slug in ids:
            return match[0]
        ids.add(slug)
        return f'{match[1]}<span id="{escape(slug, quote=True)}"></span>{match[2]}{match[3]}'

    return _HEADING.sub(with_localized_anchor, html)


def on_post_page(output, *, page, config):
    # Vercel serves dotted directory names without their trailing slash.
    # Keep relative links and assets anchored to the MkDocs page directory.
    path = urlsplit(page.canonical_url or "").path
    if path.endswith("/") and "." in path.rstrip("/").rsplit("/", 1)[-1]:
        return output.replace("<head>", f'<head><base href="{escape(path, quote=True)}">', 1)
    return output
