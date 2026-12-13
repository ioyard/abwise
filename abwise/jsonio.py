"""Input text decoding, and JSON loading that fails cleanly on pathological nesting and
repeated keys.

Standard library only, so the CLI modules and ``state`` can import it without numpy.
"""

from __future__ import annotations

import json
from typing import Any

_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


class WorkbookInputError(ValueError):
    """An Excel workbook was read where CSV or JSON text was expected."""


def decode_utf8(data: bytes, *, piped: bool = False) -> str:
    """Decode input bytes as UTF-8, dropping one byte-order mark as Excel's "CSV UTF-8" adds.

    Raise ``ValueError`` naming the encoding problem and how to re-save the file: UTF-16
    (Excel's "Unicode Text" or Windows PowerShell's default, found by its byte-order mark or a
    NUL byte in the first character) or any other byte that is not UTF-8, such as a
    Windows-1252 accent, by its line. The fix names JSON when the text starts with ``{`` or
    ``[`` and CSV otherwise. An Excel workbook (a zip archive) is named as such, with a fix
    for ``piped`` stdin, which no command reads as a workbook.
    """
    if data.startswith(b"PK\x03\x04"):
        fix = (
            "Pass the .xlsx file as INPUT (workbooks cannot be piped on stdin)"
            if piped
            else "Pass the .xlsx file as the input without --input-format"
        )
        raise WorkbookInputError(
            f"Input is an Excel workbook, not CSV or JSON text. {fix}, or export the sheet as CSV."
        )
    utf16 = data.startswith(_UTF16_BOMS) or b"\0" in data[:2]
    text = data.decode("utf-16", "replace") if utf16 else data.decode("utf-8", "replace")
    is_json = text.lstrip("\ufeff \t\r\n")[:1] in ("{", "[")
    if utf16:
        if is_json:
            raise ValueError(
                "Input is UTF-16 text (Windows PowerShell's default for > and Out-File), not "
                "UTF-8. Write it with Out-File -Encoding utf8, or convert it: "
                "iconv -f UTF-16 -t UTF-8 in.json > out.json"
            )
        raise ValueError(
            "Input is UTF-16 text (Excel's 'Unicode Text'), not UTF-8. Re-save it as "
            "'CSV UTF-8 (Comma delimited)', or convert it: iconv -f UTF-16 -t UTF-8 in.csv > out.csv"
        )
    data = data.removeprefix(b"\xef\xbb\xbf")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = data.count(b"\n", 0, exc.start) + 1
        fix = (
            "Save it as UTF-8, or convert it: iconv -f CP1252 -t UTF-8 in.json > out.json"
            if is_json
            else "Re-save it as 'CSV UTF-8 (Comma delimited)', or convert it: "
            "iconv -f CP1252 -t UTF-8 in.csv > out.csv"
        )
        raise ValueError(
            f"Input is not UTF-8: byte 0x{data[exc.start]:02x} on line {line} is not valid UTF-8 "
            f"(Windows-1252 and Latin-1 exports do this). {fix}"
        ) from None


# Far deeper than any abwise input or state file (the deepest, a CUPED covariate gram inside
# a stratum, is under 10 levels), and far below the recursion limit that dataclasses.asdict,
# json.dumps and the parser itself hit.
MAX_JSON_DEPTH = 64


def _depth_exceeds(value: Any, limit: int) -> bool:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if depth > limit:
            return True
        stack.extend((child, depth + 1) for child in children)
    return False


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"Duplicate JSON key {key!r}: each key may appear only once per object."
            )
        result[key] = value
    return result


def loads_json(raw: str) -> Any:
    """``json.loads`` that rejects nesting deeper than ``MAX_JSON_DEPTH`` and repeated keys.

    Both raise ``ValueError``. ``json.loads`` alone keeps the last value of a repeated key,
    so a concatenated payload was analysed with its second copy and no warning.

    Input past the interpreter's recursion limit used to crash the parser, and input just
    under it parsed, then crashed later in ``dataclasses.asdict`` with a traceback.
    """
    try:
        value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except RecursionError:
        value = None
        too_deep = True
    else:
        too_deep = _depth_exceeds(value, MAX_JSON_DEPTH)
    if too_deep:
        raise ValueError(f"JSON is nested too deeply (more than {MAX_JSON_DEPTH} levels).")
    return value
