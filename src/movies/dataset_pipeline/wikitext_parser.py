"""Convert raw wikitext to sections, subsections, and unchunked paragraphs.

The lead becomes Introduction. Headings deeper than level three are flattened
into sibling subsections. Templates (including their parameter values) are
discarded rather than expanded. Empty sections are kept for inspection.
"""

import re
from pathlib import Path

import mwparserfromhell
from mwparserfromhell import nodes
from mwparserfromhell.wikicode import Wikicode


DISCARDED_TAGS = {"ref", "references", "table", "gallery", "imagemap", "timeline"}
BLOCK_TAGS = {"p", "div", "blockquote", "li", "ul", "ol", "dl", "dt", "dd", "hr"}
MEDIA_NAMESPACES = {"file", "image", "media", "category"}


def readable_text(code):
    """Render visible prose recursively, without expanding MediaWiki templates."""
    parts = []
    for node in code.nodes:
        if isinstance(node, (nodes.Template, nodes.Comment, nodes.Argument)):
            continue
        if isinstance(node, nodes.Wikilink):
            namespace = str(node.title).strip().split(":", 1)[0].casefold()
            if namespace not in MEDIA_NAMESPACES:
                parts.append(readable_text(node.text if node.text is not None else node.title))
        elif isinstance(node, nodes.ExternalLink):
            if node.title is not None:
                parts.append(readable_text(node.title))
        elif isinstance(node, nodes.HTMLEntity):
            parts.append(node.normalize())
        elif isinstance(node, nodes.Tag):
            tag = str(node.tag).strip().casefold()
            if tag in DISCARDED_TAGS:
                parts.append("\n\n" if tag in {"table", "gallery", "imagemap", "timeline"} else "")
            elif tag == "br":
                parts.append("\n")
            else:
                content = readable_text(node.contents) if node.contents else ""
                parts.append(f"\n\n{content}\n\n" if tag in BLOCK_TAGS else content)
        else:
            parts.append(str(node))
    return "".join(parts)


def paragraphs(code):
    text = readable_text(code)
    text = re.sub(r"__(?:NOTOC|FORCETOC|TOC|NOEDITSECTION)__", "", text)
    return [
        cleaned for paragraph in re.split(r"\n\s*\n", text)
        if (cleaned := " ".join(paragraph.split()))
    ]


def parse_wikitext(wikitext, title):
    code = mwparserfromhell.parse(wikitext.replace("\r\n", "\n").replace("\r", "\n"))
    section = {"title": "Introduction", "paragraphs": [], "subsections": []}
    sections = [section]
    target = section["paragraphs"]
    buffer = []

    for node in code.nodes:
        if not isinstance(node, nodes.Heading):
            buffer.append(node)
            continue

        target.extend(paragraphs(Wikicode(buffer)))
        buffer = []
        heading = " ".join(readable_text(node.title).split())
        if node.level <= 2:
            section = {"title": heading, "paragraphs": [], "subsections": []}
            sections.append(section)
            target = section["paragraphs"]
        else:
            subsection = {"title": heading, "paragraphs": []}
            section["subsections"].append(subsection)
            target = subsection["paragraphs"]

    target.extend(paragraphs(Wikicode(buffer)))
    if not sections[0]["paragraphs"] and not sections[0]["subsections"]:
        sections.pop(0)
    return {"title": title, "sections": sections}


def parse_file(path):
    path = Path(path)
    title = re.sub(r"^\d{3}_\d{4}_", "", path.stem).replace("_", " ")
    return parse_wikitext(path.read_text(encoding="utf-8"), title)
