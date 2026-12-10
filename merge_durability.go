package nutsdb

import (
	"errors"
	"os"
	"runtime"
	"syscall"
)

// Durability hooks of the merge V2 crash-consistency barrier. Production code
// always runs the real OS operations; tests replace them to record the order
// of the barrier steps and to inject a failure at one specific step, restoring
// the originals with t.Cleanup.
var (
	// mergeSyncFile fsyncs the merge manifest tmp file before it is renamed
	// over the manifest.
	mergeSyncFile = (*os.File).Sync

	// mergeSyncDir fsyncs a directory so that the entries created, renamed or
	// unlinked inside it survive a process restart (and, with a real power
	// loss, stable storage).
	mergeSyncDir = syncDir

	// mergeRenameFile publishes a synced tmp file under its final name.
	mergeRenameFile = os.Rename

	// mergeRemoveFile unlinks a merge output, an old file or the manifest.
	mergeRemoveFile = os.Remove

	// mergeSyncDataFile syncs a merge output data file before it is closed.
	mergeSyncDataFile = func(f *DataFile) error { return f.Sync() }

	// mergeNewHintWriter creates the hint file writer of a merge output.
	mergeNewHintWriter = func(path string) (hintWriter, error) {
		w := &HintFileWriter{}
		if err := w.Create(path); err != nil {
			return nil, err
		}
		return w, nil
	}
)

// removeMergeFile invokes beforeRemove (typically closing a cached descriptor)
// right before unlinking path through the injectable mergeRemoveFile hook.
func removeMergeFile(path string, beforeRemove func(path string)) error {
	if beforeRemove != nil {
		beforeRemove(path)
	}
	if err := mergeRemoveFile(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// syncDir fsyncs a directory so that directory entry changes (file creation,
// rename and unlink) are persisted. Windows cannot fsync a directory handle and
// persists directory entries itself.
func syncDir(dir string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer func() { _ = d.Close() }()
	if err := d.Sync(); err != nil && !errors.Is(err, syscall.EINVAL) {
		return err
	}
	return nil
}
