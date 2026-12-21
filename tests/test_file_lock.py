# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the portable file lock helper (issue #46: no fcntl on Windows)."""

import os
import subprocess
import sys

import pytest

from flagscale_agent.react.file_lock import lock_exclusive_nb, unlock


def _open(path):
    return os.open(path, os.O_CREAT | os.O_RDWR, 0o644)


class TestFileLock:
    def test_second_handle_is_refused_until_release(self, tmp_path):
        p = str(tmp_path / "lock")
        fd1, fd2 = _open(p), _open(p)
        try:
            lock_exclusive_nb(fd1)
            with pytest.raises(OSError):
                lock_exclusive_nb(fd2)
            unlock(fd1)
            lock_exclusive_nb(fd2)
            unlock(fd2)
        finally:
            os.close(fd1)
            os.close(fd2)

    def test_closing_the_holder_releases_the_lock(self, tmp_path):
        p = str(tmp_path / "lock")
        fd1 = _open(p)
        lock_exclusive_nb(fd1)
        os.close(fd1)
        fd2 = _open(p)
        try:
            lock_exclusive_nb(fd2)
            unlock(fd2)
        finally:
            os.close(fd2)

    def test_locked_file_contents_stay_readable_and_writable(self, tmp_path):
        # session.py writes holder diagnostics into the locked file and other
        # processes read them back; Windows locks must not block that.
        p = str(tmp_path / "lock")
        fd = _open(p)
        try:
            lock_exclusive_nb(fd)
            os.truncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b'{"pid": 1}')
            with open(p, encoding="utf-8") as f:
                assert f.read() == '{"pid": 1}'
            unlock(fd)
        finally:
            os.close(fd)

    def test_lock_preserves_file_position(self, tmp_path):
        p = str(tmp_path / "lock")
        fd = _open(p)
        try:
            os.write(fd, b"abc")
            lock_exclusive_nb(fd)
            assert os.lseek(fd, 0, os.SEEK_CUR) == 3
            unlock(fd)
            assert os.lseek(fd, 0, os.SEEK_CUR) == 3
        finally:
            os.close(fd)


_REACT = os.path.join(os.path.dirname(__file__), os.pardir, "flagscale_agent", "react")


def test_session_does_not_import_fcntl_directly():
    """Regression for #46: only file_lock may touch fcntl (runs on any OS)."""
    with open(os.path.join(_REACT, "session.py"), encoding="utf-8") as f:
        assert "import fcntl" not in f.read()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only startup check")
def test_agent_imports_on_windows():
    """Regression for #46: the agent package imports with no fcntl module."""
    out = subprocess.run(
        [sys.executable, "-c", "import flagscale_agent.react.agent"],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
