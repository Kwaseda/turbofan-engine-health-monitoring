import io
import zipfile

import pytest

from download import FILES, extract


def make_zip(names):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name in names:
            zipped.writestr(name, name)
    return buffer.getvalue()


def test_only_the_data_files_are_written(tmp_path):
    extract(
        make_zip([f"CMAPSSData/{name}" for name in FILES] + ["../other.txt"]), tmp_path / "data"
    )
    assert sorted(path.name for path in (tmp_path / "data").iterdir()) == sorted(FILES)
    assert not (tmp_path / "other.txt").exists()


def test_an_incomplete_archive_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="RUL_FD004"):
        extract(make_zip(FILES[:-1]), tmp_path)
