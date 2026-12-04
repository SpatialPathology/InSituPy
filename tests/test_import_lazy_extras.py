"""Optional-extra submodules are lazy attributes with an install hint (U-B29)."""

import subprocess
import sys
import textwrap


def _run(code: str):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, timeout=300,
    )


def test_spatialdata_missing_gives_install_hint():
    res = _run("""
        import sys
        sys.modules["spatialdata"] = None  # makes `import spatialdata` raise ImportError
        import insitupy
        from insitupy._exceptions import MissingPackageError
        assert "spatialdata" in dir(insitupy)
        try:
            insitupy.spatialdata
        except MissingPackageError as err:
            assert "insitupy-spatial[spatialdata]" in str(err), str(err)
            print("OK")
    """)
    assert res.returncode == 0, res.stderr
    assert "OK" in res.stdout


def test_lazy_extras_are_not_in_all():
    res = _run("""
        import insitupy
        assert "spatialdata" not in insitupy.__all__
        assert "interactive" not in insitupy.__all__
        ns = {}
        exec("from insitupy import *", ns)
        print("OK")
    """)
    assert res.returncode == 0, res.stderr
    assert "OK" in res.stdout


def test_unknown_attribute_still_raises_attribute_error():
    res = _run("""
        import insitupy
        assert not hasattr(insitupy, "does_not_exist")
        print("OK")
    """)
    assert res.returncode == 0, res.stderr
    assert "OK" in res.stdout
