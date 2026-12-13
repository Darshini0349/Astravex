"""Two-line element sets: parsing and validation (line numbers, lengths, checksums, catalogue numbers)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


class TLEError(ValueError):
    """Raised for malformed two-line element sets."""


def checksum(line: str) -> int:
    """Modulo-10 checksum of the first 68 characters: digits count their value, '-' counts 1."""
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68]) % 10


@dataclass(frozen=True)
class TLE:
    line1: str
    line2: str
    name: str | None = None

    @property
    def norad_id(self) -> int:
        return int(self.line1[2:7])

    @property
    def epoch(self) -> datetime:
        """UTC epoch from columns 19-32 of line 1 (two-digit year: 57-99 -> 19xx, 00-56 -> 20xx)."""
        yy = int(self.line1[18:20])
        day = float(self.line1[20:32])
        year = 1900 + yy if yy >= 57 else 2000 + yy
        return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)

    @property
    def label(self) -> str:
        return self.name or f"NORAD {self.norad_id}"


def parse_tle(text: str, name: str | None = None) -> TLE:
    """Parse two lines, or three with a leading name line ("ISS (ZARYA)" or "0 ISS (ZARYA)")."""
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) == 3:
        name = name or lines[0].removeprefix("0 ").strip()
        lines = lines[1:]
    if len(lines) != 2:
        raise TLEError(f"expected 2 or 3 non-empty lines, got {len(lines)}")
    l1, l2 = lines
    for i, ln in ((1, l1), (2, l2)):
        if len(ln) < 69:
            raise TLEError(f"line {i} has {len(ln)} characters, expected 69")
        if ln[0] != str(i) or ln[1] != " ":
            raise TLEError(f"line {i} must start with '{i} '")
        if not ln[68].isdigit() or int(ln[68]) != checksum(ln):
            raise TLEError(f"line {i} checksum mismatch (expected {checksum(ln)}, found {ln[68]!r})")
    if l1[2:7] != l2[2:7]:
        raise TLEError(f"catalogue numbers differ between the lines ({l1[2:7]!r} vs {l2[2:7]!r})")
    return TLE(l1[:69], l2[:69], name)
