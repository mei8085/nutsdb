//go:build linux

// Copyright 2019 The nutsdb Author. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package fileio

import (
	"os"
	"syscall"
)

// syncFileData flushes the file's data to stable storage. It prefers
// fdatasync, which skips the metadata flush that fsync performs and is
// noticeably cheaper for append-only data files whose size has already been
// preallocated. If fdatasync is unavailable the call falls back to fsync.
func syncFileData(f *os.File) error {
	if sc, err := f.SyscallConn(); err == nil {
		var sysErr error
		if cerr := sc.Control(func(fd uintptr) {
			sysErr = syscall.Fdatasync(int(fd))
		}); cerr == nil {
			if sysErr == nil {
				return nil
			}
			// Fall back for filesystems that do not implement fdatasync.
			if sysErr == syscall.EINVAL || sysErr == syscall.ENOSYS {
				return f.Sync()
			}
			return sysErr
		}
	}
	return f.Sync()
}
