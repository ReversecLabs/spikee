import os
import stat
import sys

import pytest

from spikee.utilities.files import append_jsonl_entry, write_jsonl_file


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX modes")
def test_results_files_are_owner_only(tmp_path):
    out = tmp_path / "results.jsonl"
    out.write_text("old\n", encoding="utf-8")
    out.chmod(0o644)  # pre-existing world-readable file must tighten
    write_jsonl_file(out, [{"prompt": "x", "response": "y"}])
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    append_jsonl_entry(out, {"prompt": "a"}, __import__("threading").Lock())
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
