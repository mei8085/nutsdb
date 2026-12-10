package nutsdb

import (
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/nutsdb/nutsdb/internal/core"
)

// recoverMergeManifest reconciles the on-disk merge state left by an
// interrupted merge with the file set that index recovery will replay.
//
// It runs both at DB open (before buildIndexes) and at the start of every
// merge (while the database is live), so a leftover manifest from an earlier
// interrupted merge can never be overwritten by a new merge's "writing"
// manifest and then abandoned together with stale old files.
func (db *DB) recoverMergeManifest() error {
	manifest, err := loadMergeManifest(db.opt.Dir)
	if err != nil {
		return err
	}
	if manifest == nil {
		// A crash while writing the very first manifest leaves its temp file
		// behind without a manifest to recover from.
		return removeMergeManifestTemp(db.opt.Dir)
	}

	switch manifest.Status {
	case manifestStatusWriting:
		// The merge never reached its commit point. Its outputs use sequence
		// numbers above every merge file recorded in PendingOldFileIDs; purge
		// exactly those new outputs (both .dat and orphan .hint files) and
		// keep the files the merge was rewriting.
		keep := make(map[int64]struct{}, len(manifest.PendingOldFileIDs))
		for _, fid := range manifest.PendingOldFileIDs {
			if !IsMergeFile(fid) {
				continue
			}
			keep[fid] = struct{}{}
		}
		if err := purgeMergeFilesWithHook(db.opt.Dir, keep, db.closeCachedFd); err != nil {
			return fmt.Errorf("purge stale merge files: %w", err)
		}
		if err := mergeSyncDir(db.opt.Dir); err != nil {
			return fmt.Errorf("sync dir after purging merge files: %w", err)
		}
		if err := removeMergeManifest(db.opt.Dir); err != nil {
			return err
		}

	case manifestStatusCommitted:
		// The merge's commit point (the committed manifest rename) is durable.
		// The new merge files are the authoritative state; any interruption
		// between commit and finalization/cleanup must not invalidate them.
		// Finish the interrupted finalization by rebuilding any hint files
		// of the committed generation from their complete data files.
		if err := db.repairCommittedMergeHints(manifest); err != nil {
			return fmt.Errorf("repair committed merge hints: %w", err)
		}

		// The committed merge replaced every file in PendingOldFileIDs. Remove
		// them (idempotent: a previous recovery or a partial cleanup may
		// already have unlinked some). New writes and deletes made after the
		// merge cut point live in newer positive FileIDs and are not listed, so
		// they are never touched here and replay after the negative merge IDs.
		for _, fid := range manifest.PendingOldFileIDs {
			dataPath := getDataPath(fid, db.opt.Dir)
			db.closeCachedFd(dataPath)
			if err := removeMergeFile(dataPath, nil); err != nil {
				return fmt.Errorf("remove old data file %d: %w", fid, err)
			}
			hintPath := getHintPath(fid, db.opt.Dir)
			db.closeCachedFd(hintPath)
			if err := removeMergeFile(hintPath, nil); err != nil {
				return fmt.Errorf("remove old hint file %d: %w", fid, err)
			}
		}
		if err := removeMergeManifestTemp(db.opt.Dir); err != nil {
			return err
		}
		// The removals must be durable before the manifest goes away, so that
		// a crash cannot resurrect an old file next to a merge file that already
		// replaced it.
		if err := mergeSyncDir(db.opt.Dir); err != nil {
			return fmt.Errorf("sync dir after removing old files: %w", err)
		}
		if err := removeMergeManifest(db.opt.Dir); err != nil {
			return err
		}

	default:
		return fmt.Errorf("unknown merge manifest status %q", manifest.Status)
	}

	return nil
}

// closeCachedFd closes the file descriptor cached for path, if any. Recovery
// may run while the database is live (a leftover manifest from an interrupted
// merge), so a cached descriptor must not survive the removal of its file.
// The file manager is not initialized in every call path, hence the nil checks.
func (db *DB) closeCachedFd(path string) {
	if db == nil || db.fm == nil || db.fm.fdm == nil {
		return
	}
	_ = db.fm.fdm.CloseByPath(path)
}

// committedMergeSeqRange returns the inclusive range of merge sequence numbers
// produced by the merge that wrote the given committed manifest. Output
// sequences are assigned contiguously starting just above the highest merge
// sequence recorded among the pending old files, and MergeSeqMax records the
// last output sequence (-1 when the merge produced no output file).
func committedMergeSeqRange(manifest *mergeManifest) (start, end int, ok bool) {
	maxOldSeq := -1
	for _, fid := range manifest.PendingOldFileIDs {
		if IsMergeFile(fid) {
			if seq := GetMergeSeq(fid); seq > maxOldSeq {
				maxOldSeq = seq
			}
		}
	}
	start = maxOldSeq + 1
	end = manifest.MergeSeqMax
	if end < start {
		return 0, 0, false
	}
	return start, end, true
}

// repairCommittedMergeHints rescans the data files of the committed merge
// generation and rewrites their hint files. A crash in the commit→finalize
// window can leave hint files with an unflushed tail (the collector buffers up
// to flushEvery entries and only closes during finalize) or even zero length,
// while the data files contain every rewritten entry. Rebuilding from the data
// files makes the fast hint recovery complete again.
func (db *DB) repairCommittedMergeHints(manifest *mergeManifest) error {
	start, end, ok := committedMergeSeqRange(manifest)
	if !ok {
		return nil
	}
	dir := db.opt.Dir
	for seq := start; seq <= end; seq++ {
		fileID := GetMergeFileID(seq)
		dataPath := getMergeDataPath(dir, seq)
		if _, err := os.Stat(dataPath); err != nil {
			if errors.Is(err, os.ErrNotExist) {
				// The data file is gone; leave any hint alone and let index
				// recovery report the missing data through its normal paths.
				continue
			}
			return err
		}
		if err := rebuildMergeHintFile(db, seq, fileID, dataPath, getMergeHintPath(dir, seq)); err != nil {
			// A rebuild failure must not leave a half-written hint that
			// loadHintFile would trust; drop it so buildIndexes scans the
			// authoritative data file instead.
			_ = removeMergeFile(getMergeHintPath(dir, seq), nil)
			return fmt.Errorf("rebuild hint for merge seq %d: %w", seq, err)
		}
	}
	return nil
}

// rebuildMergeHintFile streams a merge data file and writes a complete hint
// file for it. It is the recovery counterpart of the merge output finalization.
func rebuildMergeHintFile(db *DB, seq int, fileID int64, dataPath, hintPath string) error {
	fr, err := newFileRecovery(dataPath, db.opt.BufferSizeOfRecovery)
	if err != nil {
		return err
	}
	defer func() { _ = fr.release() }()

	hintWriter, err := mergeNewHintWriter(hintPath)
	if err != nil {
		return err
	}
	closed := false
	closeWriter := func() error {
		if closed {
			return nil
		}
		closed = true
		return hintWriter.Close()
	}
	defer func() { _ = closeWriter() }()

	off := int64(0)
	for off < fr.size {
		start := off
		entry, err := fr.readEntry(off)
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, ErrIndexOutOfBound) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, core.ErrHeaderSizeOutOfBounds) {
				break
			}
			return fmt.Errorf("read entry at offset %d: %w", off, err)
		}
		if entry == nil {
			break
		}
		sz := entry.Size()
		if sz <= 0 {
			off++
			continue
		}
		off += sz

		hint := newHintEntryFromEntry(entry, fileID, uint64(start))
		if err := hintWriter.Write(hint); err != nil {
			return fmt.Errorf("write hint at offset %d: %w", start, err)
		}
	}

	if err := hintWriter.Sync(); err != nil {
		return fmt.Errorf("sync hint file: %w", err)
	}
	return closeWriter()
}
