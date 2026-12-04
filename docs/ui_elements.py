"""MkDocs hook that marks mentions of UI elements of WEBKNOSSOS.

Some UI elements only show an icon, e.g. the tabs of the right sidebar and the
tools of the toolbar. Mentions in the WEBKNOSSOS pages, such as "the Segments
tab" or "the Brush tool", are rendered with the icon of the element and a
tooltip that describes it and says where it is. The elements are listed in
`webknossos/ui/ui_elements.yml`, the icons are read from the frontend sources
of the webknossos repository (wk-repo).
"""

import base64
import html
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, Files
from mkdocs.structure.pages import Page

ELEMENTS_FILE = "webknossos/ui/ui_elements.yml"
ICONS_DIR = "wk-repo/frontend/assets/images/icons"
CSS_FILE = "assets/stylesheets/wk-ui-elements.css"
# The changelogs and migration guides describe history; they keep their plain text.
EXCLUDED_PAGES = {
    "webknossos/CHANGELOG.released.md",
    "webknossos/MIGRATIONS.released.md",
}


@dataclass
class UiElement:
    id: str
    kind: str
    title: str
    location: str
    description: str
    icon_svg: str | None


_elements: dict[tuple[str, str], UiElement] = {}  # (word, lower-case name) -> element
_pattern: re.Pattern[str] | None = None


def on_config(config: MkDocsConfig) -> MkDocsConfig:
    global _pattern
    _elements.clear()
    _pattern = None

    elements_file = Path(config.docs_dir) / ELEMENTS_FILE
    if not elements_file.exists():
        return config
    icons_dir = Path(config.config_file_path).parent / ICONS_DIR

    for group in yaml.safe_load(elements_file.read_text())["groups"]:
        words = group["words"]
        for entry in group["elements"]:
            icon_svg = None
            if "icon" in entry:
                icon_file = icons_dir / entry["icon"]
                if not icon_file.exists():
                    raise PluginError(
                        f"Icon of the UI element {entry['id']!r} not found: {icon_file}"
                    )
                icon_svg = icon_file.read_text()
            element = UiElement(
                id=entry["id"],
                kind=words[0],
                title=entry["title"],
                location=group["location"],
                description=entry["description"],
                icon_svg=icon_svg,
            )
            for name in [entry["title"], *entry.get("aliases", [])]:
                for word in words:
                    _elements[(word, name.lower())] = element

    names = "|".join(
        re.escape(name)
        for name in sorted({name for _, name in _elements}, key=len, reverse=True)
    )
    words = "|".join(re.escape(word) for word in sorted({w for w, _ in _elements}))
    _pattern = re.compile(
        # A name, optionally as the text of a link, followed by its word (e.g. "tab").
        rf"(?P<element>(?<![\w-])(?P<name>{names})(?![\w-])"
        rf"(?=(?:\]\([^)]*\))?\s+(?P<word>{words})\b))"
        # Skipped: images (the alt text can't contain HTML), inline code, HTML tags and link targets.
        r"|!\[[^\]]*\]\([^)]*\)|`[^`]*`|<[^>]+>|\]\([^)]*\)",
        re.IGNORECASE,
    )
    config.extra_css.append(CSS_FILE)
    return config


def on_files(files: Files, config: MkDocsConfig) -> Files:
    # The element list is an input of the build, not a page.
    elements_file = files.get_file_from_path(ELEMENTS_FILE)
    if elements_file is not None:
        files.remove(elements_file)
    if _elements:
        files.append(File.generated(config, CSS_FILE, content=_icons_css()))
    return files


def on_page_markdown(markdown: str, page: Page, **kwargs: object) -> str:
    if (
        _pattern is None
        or not page.file.src_uri.startswith("webknossos/")
        or page.file.src_uri in EXCLUDED_PAGES
    ):
        return markdown
    return decorate(markdown)


def decorate(markdown: str) -> str:
    assert _pattern is not None

    def replace(match: re.Match[str]) -> str:
        if match.group("element") is None:
            return match.group(0)
        name = match.group("name")
        element = _elements.get((match.group("word").lower(), name.lower()))
        if element is None:
            return match.group(0)
        tooltip = (
            f"{element.title} {element.kind} in the {element.location}: "
            f"{element.description}"
        )
        icon = " data-wk-icon" if element.icon_svg is not None else ""
        return (
            f'<span class="wk-ui-element" data-wk-element="{element.id}"{icon} '
            f'title="{html.escape(tooltip)}">{html.escape(name)}</span>'
        )

    lines = []
    fence: str | None = None
    for line in markdown.split("\n"):
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
        elif stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
        # Titles of admonitions and content tabs are quoted, they can't contain HTML attributes.
        elif not stripped.startswith(("!!!", "???", "===", "<!--")):
            line = _pattern.sub(replace, line)
        lines.append(line)
    return "\n".join(lines)


def _icons_css() -> str:
    rules = []
    for element in {e.id: e for e in _elements.values()}.values():
        if element.icon_svg is None:
            continue
        data = base64.b64encode(element.icon_svg.encode()).decode()
        rules.append(
            f'.wk-ui-element[data-wk-element="{element.id}"] '
            f'{{ --wk-icon: url("data:image/svg+xml;base64,{data}"); }}'
        )
    return "\n".join(rules) + "\n"
