"""
HTML Parser for Google Gemini MyActivity.html export.

Extracts individual conversation entries with their prompts, timestamps,
and response content from the Google Takeout Gemini activity HTML file.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional


@dataclass
class GeminiEntry:
    """A single Gemini conversation entry."""
    prompt: str
    timestamp: datetime
    timestamp_raw: str
    response_text: str
    attachments: list[str] = field(default_factory=list)
    index: int = 0


class _GeminiHTMLParser(HTMLParser):
    """
    State-machine parser for Google Takeout Gemini MyActivity.html.

    Structure per entry:
      <div class="outer-cell ...">
        <div class="mdl-grid">
          <div class="header-cell ...">Gemini Apps</div>
          <div class="content-cell mdl-cell--6-col mdl-typography--body-1">
            Prompted [prompt text]<br>
            [optional: Attached N file(s).<br>- <a>filename</a><br>]
            [timestamp]<br>
            [response HTML...]
          </div>
          <div class="content-cell ... mdl-typography--text-right"></div>
          <div class="content-cell ... mdl-typography--caption">...</div>
        </div>
      </div>
    """

    TIMESTAMP_PATTERN = re.compile(
        r'([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4},\s+\d{1,2}:\d{2}:\d{2}\s+[AP]M\s+\w+)'
    )
    TIMESTAMP_FORMATS = [
        "%b %d, %Y, %I:%M:%S %p %Z",
        "%b %d, %Y, %I:%M:%S %p",
    ]

    def __init__(self):
        super().__init__()
        self.entries: list[GeminiEntry] = []

        self._in_content_cell = False
        self._current_text_parts: list[str] = []
        self._depth = 0

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        classes = attrs_dict.get("class", "")

        if tag == "div" and "content-cell" in classes and "mdl-typography--body-1" in classes:
            if "mdl-typography--text-right" not in classes and "mdl-typography--caption" not in classes:
                self._in_content_cell = True
                self._depth = 1
                self._current_text_parts = []
                return

        if self._in_content_cell:
            if tag == "div":
                self._depth += 1
            if tag == "br":
                self._current_text_parts.append("\n")

    def handle_endtag(self, tag):
        if self._in_content_cell and tag == "div":
            self._depth -= 1
            if self._depth <= 0:
                self._flush_entry()
                self._in_content_cell = False

    def handle_data(self, data):
        if self._in_content_cell:
            self._current_text_parts.append(data)

    def _flush_entry(self):
        raw = "".join(self._current_text_parts).strip()
        if not raw:
            return

        if not raw.startswith("Prompted"):
            return

        lines = raw.split("\n")
        lines = [l.strip() for l in lines if l.strip()]

        prompt = ""
        timestamp_raw = ""
        timestamp = None
        response_lines = []
        attachments = []

        state = "prompt"
        for line in lines:
            if state == "prompt":
                if line.startswith("Prompted"):
                    prompt = line[len("Prompted"):].strip()
                    state = "meta"
                continue

            if state == "meta":
                if line.startswith("Attached"):
                    continue
                if line.startswith("- "):
                    attachments.append(line[2:].strip())
                    continue

                ts_match = self.TIMESTAMP_PATTERN.search(line)
                if ts_match:
                    timestamp_raw = ts_match.group(1)
                    timestamp = self._parse_timestamp(timestamp_raw)
                    state = "response"
                    remainder = line[ts_match.end():].strip()
                    if remainder:
                        response_lines.append(remainder)
                    continue

                response_lines.append(line)
                state = "response"
                continue

            response_lines.append(line)

        if timestamp is None:
            for line in lines:
                ts_match = self.TIMESTAMP_PATTERN.search(line)
                if ts_match:
                    timestamp_raw = ts_match.group(1)
                    timestamp = self._parse_timestamp(timestamp_raw)
                    break

        if timestamp is None:
            return

        response_text = "\n".join(response_lines).strip()

        self.entries.append(GeminiEntry(
            prompt=prompt,
            timestamp=timestamp,
            timestamp_raw=timestamp_raw,
            response_text=response_text,
            attachments=attachments,
        ))

    def _parse_timestamp(self, raw: str) -> Optional[datetime]:
        cleaned = re.sub(r'\s+(EDT|EST|PST|PDT|CST|CDT|MST|MDT|UTC)\s*$', '', raw).strip()
        for fmt in self.TIMESTAMP_FORMATS:
            try:
                return datetime.strptime(cleaned, fmt)
            except ValueError:
                continue

        try:
            return datetime.strptime(raw, self.TIMESTAMP_FORMATS[0])
        except ValueError:
            return None


def parse_gemini_html(html_path: str | Path) -> list[GeminiEntry]:
    """
    Parse a Google Takeout Gemini MyActivity.html file.

    Returns entries sorted chronologically (oldest first),
    each with a 0-based index assigned.
    """
    html_path = Path(html_path)
    content = html_path.read_text(encoding="utf-8")

    parser = _GeminiHTMLParser()
    parser.feed(content)

    entries = sorted(parser.entries, key=lambda e: e.timestamp)
    for i, entry in enumerate(entries):
        entry.index = i

    return entries


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "input/gemini_chats/MyActivity.html"
    entries = parse_gemini_html(path)

    print(f"Parsed {len(entries)} entries")
    print(f"Date range: {entries[0].timestamp} — {entries[-1].timestamp}")
    print()
    for e in entries[:5]:
        print(f"[{e.index}] {e.timestamp_raw}")
        print(f"    Prompt: {e.prompt[:80]}...")
        print(f"    Response: {len(e.response_text)} chars")
        print()
