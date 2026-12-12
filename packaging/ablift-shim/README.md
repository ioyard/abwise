# ablift is now abwise

This project moved to **abwise**. This package exists so `pip install ablift` keeps working: it only depends on `abwise`.

```bash
uv tool install abwise
```

The `ablift` command still works, with a deprecation note, until abwise 2.0. Source and docs: https://github.com/ioyard/abwise

Maintainers: build the shim with `uv build packaging/ablift-shim` (also checked by `tests/test_shim_build.py`).
