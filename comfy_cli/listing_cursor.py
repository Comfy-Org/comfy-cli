"""Bounded reads of a cursor listing for the discovery commands.

``build ls``, ``build release ls`` and ``deploy ls`` read listings the server
pages with its own cursor. A discovery command returns at most ``limit`` rows
and a ``nextCursor`` that continues exactly where it stopped, even when it
stopped part-way through a server page (a row filter, such as an exact-name
check or hiding deleted deployments, decides how many rows of a page are
used). So the cursor this CLI hands out is its own: the server cursor of the
page it stopped in, plus how many raw rows of that page were already read.

A name search reads at most ``SEARCH_MAX_PAGES`` pages. When it stops before
the listing ends, the result is partial: ``complete`` is false and
``nextCursor`` continues the search.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Final

DEFAULT_LIMIT: Final = 20
MAX_LIMIT: Final = 100
#: Pages a name search reads before it reports a partial result.
SEARCH_MAX_PAGES: Final = 10
#: Rows asked for per page by a name search: the most a page may hold.
SEARCH_PAGE_SIZE: Final = MAX_LIMIT


class CursorInvalidError(ValueError):
    """A ``--cursor`` value this CLI did not hand out."""


@dataclass(frozen=True, slots=True)
class Position:
    """Where a read starts: the server cursor of a page and the raw rows of it already read."""

    after: str | None = None
    skip: int = 0


def encode_cursor(position: Position) -> str:
    raw = json.dumps({"after": position.after, "skip": position.skip}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")


def decode_cursor(text: str | None) -> Position:
    """The position a ``--cursor`` value names; no value starts at the beginning."""
    if text is None:
        return Position()
    try:
        padded = text.strip() + "=" * (-len(text.strip()) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (UnicodeError, binascii.Error, ValueError) as error:
        raise CursorInvalidError("--cursor is not a cursor this command returned") from error
    if not isinstance(data, dict):
        raise CursorInvalidError("--cursor is not a cursor this command returned")
    after = data.get("after")
    skip = data.get("skip")
    if (after is not None and (not isinstance(after, str) or not after)) or (
        not isinstance(skip, int) or isinstance(skip, bool) or skip < 0
    ):
        raise CursorInvalidError("--cursor is not a cursor this command returned")
    return Position(after, skip)


@dataclass(slots=True)
class Collected:
    rows: list[dict[str, Any]] = field(default_factory=list)
    next: Position | None = None

    @property
    def complete(self) -> bool:
        return self.next is None

    @property
    def next_cursor(self) -> str | None:
        return None if self.next is None else encode_cursor(self.next)


def collect(
    pages: Iterable[dict[str, Any]],
    rows_of: Callable[[dict[str, Any]], list[Any]],
    start: Position,
    *,
    limit: int,
    accept: Callable[[dict[str, Any]], bool] = lambda _row: True,
    max_pages: int | None = None,
) -> Collected:
    """Read ``pages`` (the first fetched at ``start.after``) until ``limit`` rows pass ``accept``.

    Stops when ``pages`` ends (``next`` is ``None``), at ``limit`` accepted
    rows, or after ``max_pages`` pages; in the last two cases ``next`` is where
    the next read starts. A page's next server cursor is its ``nextCursor``;
    the page iterator follows it.
    """
    result = Collected()
    after = start.after
    skip = start.skip
    read = 0
    iterator: Iterator[dict[str, Any]] = iter(pages)
    try:
        for page in iterator:
            read += 1
            raw = rows_of(page)
            next_after = page.get("nextCursor")
            if not isinstance(next_after, str) or not next_after:
                next_after = None
            for index, row in enumerate(raw):
                if index < skip:
                    continue
                if isinstance(row, dict) and accept(row):
                    result.rows.append(row)
                    if len(result.rows) >= limit:
                        if index + 1 < len(raw):
                            result.next = Position(after, index + 1)
                        elif next_after is not None:
                            result.next = Position(next_after, 0)
                        return result
            # A smaller page than the one the cursor was minted against leaves skip to carry.
            skip = max(0, skip - len(raw))
            # The page iterator ends the listing; a page without nextCursor is its last.
            after = next_after
            if max_pages is not None and read >= max_pages and next_after is not None:
                result.next = Position(after, skip)
                return result
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    return result


def namespaced(kind: str, value: object) -> str | None:
    """``kind:<id>`` for a usable id, else ``None``."""
    return f"{kind}:{value}" if isinstance(value, str) and value else None


def strip_namespace(kind: str, value: str) -> str:
    """The bare id of ``kind:<id>``, or ``value`` unchanged when it carries no such prefix."""
    prefix = f"{kind}:"
    return value[len(prefix) :] if value.startswith(prefix) else value
