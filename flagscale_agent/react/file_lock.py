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

"""Portable, non-blocking exclusive file locks.

POSIX uses ``fcntl.flock``. Windows has no ``fcntl``, so it uses
``msvcrt.locking`` instead.

Windows byte-range locks are mandatory: other handles cannot read locked
bytes. Callers write holder diagnostics (pid, start time) into the lock file
and other processes read them back, so on Windows we lock a single byte far
beyond any data the file will hold. The file's contents stay readable, and the
lock still excludes every other handle, including a second handle in the same
process (which matches ``flock`` semantics for separately opened files).

Both backends release the lock when the descriptor is closed or the process
exits.
"""

import os
import sys

__all__ = ["lock_exclusive_nb", "unlock"]

if sys.platform == "win32":
    import msvcrt

    # msvcrt.locking() locks from the current file position, and the CRT
    # tracks that position as a 32-bit value, so stay below 2**31.
    _LOCK_OFFSET = 0x7FFFFFFE
    _LOCK_NBYTES = 1

    def lock_exclusive_nb(fd: int) -> None:
        """Take an exclusive lock on ``fd`` without blocking.

        Raises OSError if another handle already holds the lock.
        """
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, _LOCK_NBYTES)
        finally:
            os.lseek(fd, pos, os.SEEK_SET)

    def unlock(fd: int) -> None:
        """Release a lock taken with lock_exclusive_nb().

        Raises OSError if ``fd`` does not hold the lock.
        """
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, _LOCK_NBYTES)
        finally:
            os.lseek(fd, pos, os.SEEK_SET)

else:
    import fcntl

    def lock_exclusive_nb(fd: int) -> None:
        """Take an exclusive lock on ``fd`` without blocking.

        Raises OSError if another open file description holds the lock.
        """
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def unlock(fd: int) -> None:
        """Release a lock taken with lock_exclusive_nb()."""
        fcntl.flock(fd, fcntl.LOCK_UN)
