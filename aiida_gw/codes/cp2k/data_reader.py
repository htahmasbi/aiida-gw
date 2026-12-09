"""Read and resolve CP2K data files (basis sets, potentials, RI basis sets)."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

_ACCURACY_RE = re.compile(
    r"(?:relative\s+accuracy\s+of\s+RI-MP2|error)[:\s_]+([\d.eE+-]+)"
)
_HEADER_RE = re.compile(r"^([A-Z][a-z]?)\s+(.+)")


def _extract_accuracy(text: str) -> float | None:
    """Extract a relative accuracy value from *text*."""
    if not text:
        return None
    m = _ACCURACY_RE.search(text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


@dataclass
class BasisEntry:
    """A single entry in a CP2K data file."""
    name: str
    header: str
    comment: str = ""
    accuracy: float | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.accuracy is None:
            acc = _extract_accuracy(self.comment)
            if acc is None:
                acc = _extract_accuracy(self.name)
            self.accuracy = acc


def _parse_lines(lines: list[str]) -> dict[str, list[BasisEntry]]:
    """Parse CP2K data file lines into ``element → [BasisEntry, ...]``."""
    entries: dict[str, list[BasisEntry]] = {}
    current_element: str | None = None
    current_name: str | None = None
    current_header: str | None = None
    prev_comment: list[str] = []
    next_comment: list[str] = []

    def _save() -> None:
        if current_element is not None and current_name is not None:
            comment = " ".join(prev_comment).strip()
            entries.setdefault(current_element, []).append(
                BasisEntry(
                    name=current_name,
                    header=current_header or "",
                    comment=comment,
                )
            )

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("#"):
            comment_text = stripped.lstrip("#").strip()
            if comment_text:
                next_comment.append(comment_text)
            continue

        m = _HEADER_RE.match(stripped)
        if m:
            _save()
            prev_comment = next_comment
            next_comment = []
            current_element = m.group(1)
            current_name = m.group(2)
            current_header = stripped

    _save()
    return entries


@functools.lru_cache(maxsize=128)
def _parse_cached(file: str | Path) -> dict[str, list[BasisEntry]]:
    """Cached version of parse_cp2k_data_file for file paths."""
    with open(file) as fh:
        return _parse_lines(fh.readlines())


def parse_cp2k_data_file(file: str | Path | IO) -> dict[str, list[BasisEntry]]:
    """Parse a CP2K data file into ``element → [BasisEntry, ...]``.

    Results for file paths (str/Path) are cached. IO objects are not cached.

    Format::

        # comment with accuracy
        Element  BasisName
          <data lines>
    """
    if isinstance(file, IO):
        return _parse_lines(file.readlines())
    return _parse_cached(file)


def list_basis_entries(
    file: str | Path,
    element: str,
) -> list[BasisEntry]:
    """Return all basis entries for *element* in *file*."""
    data = parse_cp2k_data_file(file)
    return data.get(element, [])


def resolve_ri_basis_name(
    ri_basis_file: str | Path,
    element: str,
    accuracy_target: float | None = None,
    orb_basis: str | None = None,
) -> str | None:
    """Return the RI auxiliary basis name for *element*.

    When *orb_basis* is given (e.g. ``"aug-SZV-MOLOPT-GTH-tier-1"``),
    only entries whose name contains ``RI_{orb_basis}`` are considered,
    ensuring consistency with the ORB basis set.

    When *accuracy_target* is given (e.g. ``1e-5``), picks the entry
    whose accuracy is closest to *target*.  When ``None``, picks the
    entry with the smallest error (most accurate).
    """
    entries = list_basis_entries(ri_basis_file, element)

    if orb_basis:
        prefix = f"RI_{orb_basis}"
        entries = [e for e in entries if prefix in e.name]
        if not orb_basis.endswith("-SR"):
            entries = [e for e in entries if f"{prefix}-SR" not in e.name]

    if not entries:
        return None
    if accuracy_target is not None:
        return _select_basis_by_accuracy(entries, accuracy_target)
    candidates = [e for e in entries if e.accuracy is not None]
    if candidates:
        return min(candidates, key=lambda e: e.accuracy).name
    return entries[0].name


def _select_basis_by_accuracy(
    entries: list[BasisEntry], target: float
) -> str | None:
    """Pick the entry whose accuracy is closest to *target*."""
    if not entries:
        return None
    candidates = [e for e in entries if e.accuracy is not None]
    if not candidates:
        return entries[0].name
    return min(candidates, key=lambda e: abs(e.accuracy - target)).name


def _first_token(name: str) -> str:
    """Return the first token of *name* (CP2K ignores aliases after the first)."""
    return name.split()[0]


def _orbital_candidates(basis_file: str | Path, element: str, orb_basis: str | None = None) -> list[str]:
    """Names (first token) of the orbital basis entries for *element* matching *orb_basis*, in file order.

    Entries with a ``-SR`` suffix are excluded unless *orb_basis* itself ends with ``-SR``.
    """
    entries = list_basis_entries(basis_file, element)
    if orb_basis:
        entries = [e for e in entries if orb_basis in e.name]
        if not orb_basis.endswith("-SR"):
            entries = [e for e in entries if f"{orb_basis}-SR" not in e.name]
    return [_first_token(e.name) for e in entries]


def resolve_orbital_basis_name(
    basis_file: str | Path,
    element: str,
    orb_basis: str | None = None,
) -> str | None:
    """Return the orbital basis set name for *element* from a CP2K basis file.

    When *orb_basis* is given, picks the first entry whose name contains it
    (e.g. ``"aug-SZV-MOLOPT-GTH-tier-1"``). Otherwise returns the first entry.
    Use :func:`resolve_basis_and_potential` when a matching potential is needed.
    """
    names = _orbital_candidates(basis_file, element, orb_basis)
    return names[0] if names else None


_Q_RE = re.compile(r"-q(\d+)")


def _q_number(name: str) -> int:
    """Extract the number of valence electrons from a GTH potential *name*."""
    m = _Q_RE.search(name)
    return int(m.group(1)) if m else 0


def get_supported_elements(
    basis_set_file: str | Path,
    ri_basis_set_file: str | Path | None,
    potential_file: str | Path,
    orb_basis: str | None = None,
    accuracy_target: float | None = None,
    xc_functional: str | None = None,
) -> set[str]:
    """Return elements that can be fully resolved for a GW calculation.

    An element is supported only when it has entries in all three data files
    *and* every resolver returns a concrete name for the requested settings
    (orbital basis, RI auxiliary basis, and potential).  This prevents silent
    fallback to ``DEFAULT`` (orbital basis / potential) or a missing
    ``BASIS_SET RI_AUX`` in the generated input, both of which would fail the
    run at runtime. With ``ri_basis_set_file=None`` (AUTO_RI: CP2K builds the RI
    basis itself) the RI basis is not required.
    """
    elements = set(parse_cp2k_data_file(basis_set_file).keys()) & set(parse_cp2k_data_file(potential_file).keys())
    if ri_basis_set_file is not None:
        elements &= set(parse_cp2k_data_file(ri_basis_set_file).keys())
    supported = set()
    for element in elements:
        orb, pot = resolve_basis_and_potential(
            basis_set_file, potential_file, element, orb_basis=orb_basis, xc_functional=xc_functional
        )
        if orb is None or pot is None:
            continue
        if ri_basis_set_file is not None and resolve_ri_basis_name(
            ri_basis_set_file,
            element,
            accuracy_target=accuracy_target,
            orb_basis=orb_basis,
        ) is None:
            continue
        supported.add(element)
    return supported


def resolve_potential_name(
    potential_file: str | Path,
    element: str,
    pattern: str | None = "GTH-",
    xc_functional: str | None = None,
) -> str | None:
    """Return the potential name for *element* from a CP2K POTENTIAL file.

    When *xc_functional* is given (e.g. ``"PBE"``), the pattern is
    narrowed to ``GTH-{xc_functional}`` so that only potentials matching
    that XC functional are selected from a multi-functional file.

    Otherwise, when *pattern* is given (default ``"GTH-"``), only names
    containing it are considered — this avoids picking an all-electron
    entry when a pseudopotential is wanted.

    When multiple entries match (e.g. ``GTH-PBE-q1`` and ``GTH-PBE-q9``
    for Na), the one with the **largest** q-number (most valence
    electrons) is selected, which is generally preferred for GW.
    """
    names = _potential_candidates(potential_file, element, pattern, xc_functional)
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    return max(names, key=_q_number)


def _potential_candidates(
    potential_file: str | Path, element: str, pattern: str | None = "GTH-", xc_functional: str | None = None
) -> list[str]:
    names = [_first_token(e.name) for e in list_basis_entries(potential_file, element)]
    if xc_functional:
        pattern = f"GTH-{xc_functional}"
    if pattern:
        names = [n for n in names if pattern in n]
    return names


def resolve_basis_and_potential(
    basis_file: str | Path,
    potential_file: str | Path,
    element: str,
    orb_basis: str | None = None,
    xc_functional: str | None = None,
) -> tuple[str | None, str | None]:
    """Return a *consistent* (orbital basis, potential) pair for *element*.

    Basis and pseudopotential must be optimized for the same number of valence electrons;
    CP2K master aborts otherwise ("optimized for different valence electron numbers"). Basis
    files that encode it in the name (``aug-TZVP-MOLOPT-GTH-q4-tier-1``, CP2K master
    ``BASIS_AUG_MOLOPT_GTH``) are matched to the potential with the same ``-qN``: the first
    candidate basis (file order) that has such a potential wins. E.g. Pb: basis
    ``...-q4-tier-1`` + ``GTH-PBE-q4`` rather than the largest-q ``GTH-PBE-q14``.

    If no candidate basis has a matching potential, ``(None, None)`` is returned, so the element
    counts as unsupported instead of producing an input CP2K rejects. Basis names without ``-qN``
    (older files) cannot be checked: the first basis and :func:`resolve_potential_name` are used.
    """
    bases = _orbital_candidates(basis_file, element, orb_basis)
    potentials = _potential_candidates(potential_file, element, xc_functional=xc_functional)
    if not bases or not potentials:
        return None, None
    if not any(_Q_RE.search(b) for b in bases):
        return bases[0], resolve_potential_name(potential_file, element, xc_functional=xc_functional)
    for basis in bases:
        q = _Q_RE.search(basis)
        if not q:
            continue
        matching = [p for p in potentials if _q_number(p) == int(q.group(1))]
        if matching:
            return basis, matching[0]
    return None, None
