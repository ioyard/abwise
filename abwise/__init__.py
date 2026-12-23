from typing import TYPE_CHECKING, Any

__all__ = ["__version__", "analyze", "build_markdown_report", "parse_payload"]

if TYPE_CHECKING:
    __version__: str
    from .engine import analyze, parse_payload
    from .reporting import build_markdown_report


def __getattr__(name: str) -> Any:
    # Lazy so `import abwise.cli` (every CLI call) skips numpy and importlib.metadata unless needed.
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            found = version("abwise")
        except PackageNotFoundError:  # pragma: no cover - running from an uninstalled checkout
            found = "0.0.0"
        # Kept, because --aa-resamples asks once per resample and each lookup reads the metadata.
        globals()[name] = found
        return found
    if name in ("analyze", "parse_payload"):
        from . import engine

        return getattr(engine, name)
    if name == "build_markdown_report":
        from .reporting import build_markdown_report

        return build_markdown_report
    raise AttributeError(f"module 'abwise' has no attribute {name!r}")
