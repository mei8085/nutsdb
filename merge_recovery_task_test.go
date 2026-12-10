package nutsdb

// Regression tests for the task/1002 merge-v2 recovery fixes:
//
//   - a merge whose commit point is durable must survive an interruption of
//     the finalization/cleanup window (restart must not lose data);
//   - a leftover committed manifest recovered by the next merge must not let a
//     subsequent interrupted merge replay stale positive FileIDs after the
//     negative merge files (which would roll new values back and resurrect
//     deleted keys);
//   - multi-entry transactions (only the last entry carries the Committed
//     marker) must be fully rewritten and survive a restart;
//   - merge sequence/file-name parsing and orphan purge stay strict.
//
// All helpers and test names carry the task1002 prefix so they cannot collide
// with externally supplied regression tests.

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

var task1002ErrSimulated = errors.New("task1002 simulated interruption")

func task1002Options(t *testing.T, hint bool, segment int64) Options {
	t.Helper()
	opts := DefaultOptions
	opts.Dir = t.TempDir()
	opts.SegmentSize = segment
	opts.EnableMergeV2 = true
	opts.EnableHintFile = hint
	// These scenarios model process-level interruption (Close + reopen), not
	// power loss; disabling write sync keeps the tests fast on contended disks.
	opts.SyncEnable = false
	opts.RWMode = FileIO
	return opts
}

func task1002Open(t *testing.T, opts Options) *DB {
	t.Helper()
	db, err := Open(opts)
	require.NoError(t, err)
	t.Cleanup(func() {
		if !db.IsClose() {
			_ = db.Close()
		}
	})
	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureBTree, "task1002")
	}))
	return db
}

func task1002Key(i int, width int) string {
	return fmt.Sprintf("task-key-%0*d", width, i)
}

func task1002Value(tag byte, n int) []byte {
	return bytes.Repeat([]byte{tag}, n)
}

// task1002Seed writes n keys through a single WriteBatch (which splits into
// multi-entry transactions), then overwrites ovw of them with a different value.
func task1002Seed(t *testing.T, db *DB, n, ovw, valLen int) (want map[string][]byte, deleted []string) {
	t.Helper()
	want = make(map[string][]byte, n)
	v1 := task1002Value('a', valLen)
	v2 := task1002Value('b', valLen)

	wb, err := db.NewWriteBatch()
	require.NoError(t, err)
	for i := 0; i < n; i++ {
		k := task1002Key(i, 5)
		require.NoError(t, wb.Put("task1002", []byte(k), v1, Persistent))
		want[k] = append([]byte(nil), v1...)
	}
	for i := 0; i < ovw; i++ {
		k := task1002Key(i, 5)
		require.NoError(t, wb.Put("task1002", []byte(k), v2, Persistent))
		want[k] = append([]byte(nil), v2...)
	}
	require.NoError(t, wb.Flush())
	return want, nil
}

func task1002VerifyWant(t *testing.T, db *DB, want map[string][]byte, deleted []string) {
	t.Helper()
	require.NoError(t, db.View(func(tx *Tx) error {
		for k, v := range want {
			got, err := tx.Get("task1002", []byte(k))
			if err != nil {
				return fmt.Errorf("get %s: %w", k, err)
			}
			if !bytes.Equal(got, v) {
				return fmt.Errorf("key %s value mismatch: got %d bytes %q, want %d bytes %q",
					k, len(got), task1002Head(got), len(v), task1002Head(v))
			}
		}
		for _, k := range deleted {
			if _, err := tx.Get("task1002", []byte(k)); !errors.Is(err, ErrKeyNotFound) {
				return fmt.Errorf("deleted key %s resurrected, err=%v", k, err)
			}
		}
		return nil
	}))
}

func task1002Head(b []byte) string {
	if len(b) > 12 {
		return string(b[:12])
	}
	return string(b)
}

func task1002Reopen(t *testing.T, opts Options) *DB {
	t.Helper()
	db, err := Open(opts)
	require.NoError(t, err)
	t.Cleanup(func() {
		if !db.IsClose() {
			_ = db.Close()
		}
	})
	return db
}

// TestTask1002CommittedMergeSurvivesFinalizeInterruption covers the first
// symptom: a merge that reached its committed manifest must keep all data after
// a restart even when finalization/cleanup did not run to completion.
func TestTask1002CommittedMergeSurvivesFinalizeInterruption(t *testing.T) {
	const n = 3000
	const ovw = 300
	const valLen = 100

	t.Run("HookCrashAfterCommit", func(t *testing.T) {
		opts := task1002Options(t, true, 256*KB)
		db := task1002Open(t, opts)
		want, _ := task1002Seed(t, db, n, ovw, valLen)

		oldHook := mergeV2TestHookCommitted
		mergeV2TestHookCommitted = func() error { return task1002ErrSimulated }
		t.Cleanup(func() { mergeV2TestHookCommitted = oldHook })

		err := db.Merge()
		require.ErrorIs(t, err, task1002ErrSimulated)
		mergeV2TestHookCommitted = nil

		// The committed manifest and the not-yet-cleaned old files are on
		// disk; Close releases all descriptors like a process exit.
		require.NoError(t, db.Close())

		db2 := task1002Reopen(t, opts)
		task1002VerifyWant(t, db2, want, nil)
	})

	t.Run("CommitWithoutFinalizeRepairedByRecovery", func(t *testing.T) {
		opts := task1002Options(t, true, 256*KB)
		db := task1002Open(t, opts)
		want, _ := task1002Seed(t, db, n, ovw, valLen)

		// Drive the phases in the pre-fix order: commit writes the committed
		// manifest (and pushes hints into collectors) but finalizeOutputs never
		// runs, so hint tails are unflushed and output handles are not closed.
		job := &mergeV2Job{db: db}
		require.NoError(t, job.prepare())
		require.NoError(t, job.enterWritingState())
		require.NoError(t, job.rewrite())
		require.NoError(t, job.commit())
		require.True(t, job.committed)

		require.NoError(t, db.Close())

		db2 := task1002Reopen(t, opts)
		task1002VerifyWant(t, db2, want, nil)

		// Recovery must have consumed the committed manifest.
		man, err := loadMergeManifest(opts.Dir)
		require.NoError(t, err)
		require.Nil(t, man)
	})
}

// task1002SeedLeftover builds the #714-style layout: old values for 300 keys,
// newer values for the first 100, and deletes for keys 100..199.
func task1002SeedLeftover(t *testing.T, db *DB) (want map[string][]byte, deleted []string) {
	t.Helper()
	oldVal := task1002Value('o', 96)
	newVal := task1002Value('n', 96)
	want = make(map[string][]byte)
	put := func(i int, v []byte) {
		k := fmt.Sprintf("key-%04d", i)
		require.NoError(t, db.Update(func(tx *Tx) error { return tx.Put("task1002", []byte(k), v, Persistent) }))
		want[k] = append([]byte(nil), v...)
	}
	del := func(i int) {
		k := fmt.Sprintf("key-%04d", i)
		require.NoError(t, db.Update(func(tx *Tx) error { return tx.Delete("task1002", []byte(k)) }))
		delete(want, k)
		deleted = append(deleted, k)
	}
	for i := 0; i < 300; i++ {
		put(i, oldVal)
	}
	for i := 0; i < 100; i++ {
		put(i, newVal)
	}
	for i := 100; i < 200; i++ {
		del(i)
	}
	return want, deleted
}

// task1002CrashFirstMergeAfterCommit runs a first merge up to its commit point
// without cleanup and then simulates a partial cleanup that leaves the oldest
// positive FileID files behind (the ones carrying stale values and the
// original puts of later-deleted keys).
func task1002CrashFirstMergeAndPartialCleanup(t *testing.T, db *DB) []string {
	t.Helper()
	job := &mergeV2Job{db: db}
	require.NoError(t, job.prepare())
	require.NoError(t, job.enterWritingState())
	require.NoError(t, job.rewrite())
	require.NoError(t, job.commit())
	require.True(t, job.committed)

	man, err := loadMergeManifest(db.opt.Dir)
	require.NoError(t, err)
	require.NotNil(t, man)
	require.Equal(t, manifestStatusCommitted, man.Status)

	var oldIDs []int64
	for _, fid := range man.PendingOldFileIDs {
		if !IsMergeFile(fid) {
			oldIDs = append(oldIDs, fid)
		}
	}
	require.GreaterOrEqual(t, len(oldIDs), 2, "expected several old user files, got %v", oldIDs)

	// Simulate a cleanup that was interrupted midway: unlink the newer half
	// of the old files and deliberately keep the oldest half on disk. The
	// oldest files carry the stale "old" values and the original puts of keys
	// that were deleted later, so replaying them after the merge files would
	// visibly regress the data.
	half := len(oldIDs) / 2
	var leftover []string
	for idx, fid := range oldIDs {
		if idx < half {
			leftover = append(leftover, getDataPath(fid, db.opt.Dir))
			continue
		}
		for _, p := range []string{getDataPath(fid, db.opt.Dir), getHintPath(fid, db.opt.Dir)} {
			db.closeCachedFd(p)
			if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
				t.Fatalf("remove %s: %v", p, err)
			}
		}
	}
	for _, p := range leftover {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("leftover %s should remain: %v", p, err)
		}
	}
	return leftover
}

func task1002WritePostMergeData(t *testing.T, db *DB, want map[string][]byte) {
	t.Helper()
	postVal := task1002Value('p', 96)
	for _, rng := range [][2]int{{200, 250}, {300, 400}} {
		for i := rng[0]; i < rng[1]; i++ {
			k := fmt.Sprintf("key-%04d", i)
			require.NoError(t, db.Update(func(tx *Tx) error { return tx.Put("task1002", []byte(k), postVal, Persistent) }))
			want[k] = append([]byte(nil), postVal...)
		}
	}
}

// TestTask1002LeftoverManifestSecondMerge covers the second symptom: a leftover
// committed manifest must be recovered before the next merge enumerates files
// or overwrites the manifest, and an interruption of that second merge must
// not leave stale positive FileIDs replaying after the merge files.
func TestTask1002LeftoverManifestSecondMerge(t *testing.T) {
	t.Run("SecondMergeAbortsAfterWritingState", func(t *testing.T) {
		opts := task1002Options(t, true, 32*KB)
		db := task1002Open(t, opts)
		want, deleted := task1002SeedLeftover(t, db)
		leftover := task1002CrashFirstMergeAndPartialCleanup(t, db)
		task1002WritePostMergeData(t, db, want)

		oldHook := mergeV2TestHookEnteredWriting
		mergeV2TestHookEnteredWriting = func() error {
			// prepare() must have removed the leftovers before this merge's
			// writing manifest replaced the committed one.
			for _, p := range leftover {
				if _, err := os.Stat(p); err == nil {
					t.Errorf("leftover %s must be removed before the manifest is overwritten", p)
				}
			}
			return task1002ErrSimulated
		}
		t.Cleanup(func() { mergeV2TestHookEnteredWriting = oldHook })

		err := db.Merge()
		require.ErrorIs(t, err, task1002ErrSimulated)
		mergeV2TestHookEnteredWriting = nil

		for _, p := range leftover {
			_, statErr := os.Stat(p)
			require.True(t, os.IsNotExist(statErr), "leftover %s should stay removed", p)
		}
		man, err := loadMergeManifest(opts.Dir)
		require.NoError(t, err)
		require.Nil(t, man, "aborted second merge must remove its writing manifest")

		require.NoError(t, db.Close())
		db2 := task1002Reopen(t, opts)
		task1002VerifyWant(t, db2, want, deleted)
	})

	t.Run("SecondMergeSucceeds", func(t *testing.T) {
		opts := task1002Options(t, true, 32*KB)
		db := task1002Open(t, opts)
		want, deleted := task1002SeedLeftover(t, db)
		leftover := task1002CrashFirstMergeAndPartialCleanup(t, db)
		task1002WritePostMergeData(t, db, want)

		require.NoError(t, db.Merge())

		for _, p := range leftover {
			_, statErr := os.Stat(p)
			require.True(t, os.IsNotExist(statErr), "leftover %s removed by recovery/cleanup", p)
		}
		man, err := loadMergeManifest(opts.Dir)
		require.NoError(t, err)
		require.Nil(t, man)
		if _, err := os.Stat(filepath.Join(opts.Dir, mergeManifestFileName+mergeManifestTempFileSuffix)); !os.IsNotExist(err) {
			t.Fatalf("manifest temp should be gone, stat err=%v", err)
		}

		require.NoError(t, db.Close())
		db2 := task1002Reopen(t, opts)
		task1002VerifyWant(t, db2, want, deleted)
	})
}

// TestTask1002MultiEntryTransactionMergeReopen verifies that every entry of a
// multi-entry transaction is rewritten (only the last entry is marked
// Committed on disk) and survives merge + restart. This is the correctness
// foundation of the 300k-key/150k-overwrite scale merge.
func TestTask1002MultiEntryTransactionMergeReopen(t *testing.T) {
	opts := task1002Options(t, false, 16*KB)
	db := task1002Open(t, opts)

	const n = 1000
	const ovw = 200
	v1 := task1002Value('x', 64)
	v2 := task1002Value('y', 64)
	want := make(map[string][]byte, n)

	// One transaction containing n entries: only the final encoded entry
	// carries Status=Committed.
	require.NoError(t, db.Update(func(tx *Tx) error {
		for i := 0; i < n; i++ {
			k := task1002Key(i, 5)
			if err := tx.Put("task1002", []byte(k), v1, Persistent); err != nil {
				return err
			}
			want[k] = append([]byte(nil), v1...)
		}
		return nil
	}))
	// A second multi-entry transaction overwrites the first ovw keys.
	require.NoError(t, db.Update(func(tx *Tx) error {
		for i := 0; i < ovw; i++ {
			k := task1002Key(i, 5)
			if err := tx.Put("task1002", []byte(k), v2, Persistent); err != nil {
				return err
			}
			want[k] = append([]byte(nil), v2...)
		}
		return nil
	}))

	userIDs, _, err := enumerateDataFileIDs(opts.Dir)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(userIDs), 2, "seed should span multiple segment files")

	require.NoError(t, db.Merge())
	require.NoError(t, db.Close())

	db2 := task1002Reopen(t, opts)
	task1002VerifyWant(t, db2, want, nil)
}

// TestTask1002MergeSeqAndPurgeHardening locks the strict file-name/sequence
// rules that prevent negative-sequence wrap-around and duplicate merge IDs.
func TestTask1002MergeSeqAndPurgeHardening(t *testing.T) {
	cases := []struct {
		name string
		seq  int
		ok   bool
	}{
		{"merge_0", 0, true},
		{"merge_3.dat", 3, true},
		{"merge_42.hint", 42, true},
		{"merge_-1.dat", 0, false},
		{"merge_.dat", 0, false},
		{"merge_abc.dat", 0, false},
		{"merge_1abc.dat", 0, false},
		{"merge_0.bak.dat", 0, false},
		{"merge_0.dat.dat", 0, false},
		{"merge_manifest.json", 0, false},
		{"0.dat", 0, false},
	}
	for _, tc := range cases {
		seq, ok := parseMergeSeq(tc.name)
		require.Equal(t, tc.ok, ok, "parseMergeSeq(%q) ok", tc.name)
		if ok {
			require.Equal(t, tc.seq, seq)
			require.True(t, IsMergeFile(GetMergeFileID(seq)), "valid seq must map to a negative merge FileID")
		}
	}

	dir := t.TempDir()
	mustTouch := func(name string) {
		require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644))
	}
	mustTouch("0.dat")
	mustTouch("merge_0.dat")
	mustTouch("merge_0.hint")
	mustTouch("merge_1.hint") // orphan hint, data already gone
	mustTouch("merge_2.dat")
	mustTouch("merge_2.hint")
	mustTouch(mergeManifestFileName + mergeManifestTempFileSuffix)

	keep := map[int64]struct{}{GetMergeFileID(0): {}}
	require.NoError(t, purgeMergeFiles(dir, keep))

	for _, name := range []string{"0.dat", "merge_0.dat", "merge_0.hint", mergeManifestFileName + mergeManifestTempFileSuffix} {
		// The manifest tmp is always purged by purgeMergeFilesWithHook even
		// though it is not a merge data/hint name.
		if name == mergeManifestFileName+mergeManifestTempFileSuffix {
			_, err := os.Stat(filepath.Join(dir, name))
			require.True(t, os.IsNotExist(err), "%s should be purged", name)
			continue
		}
		_, err := os.Stat(filepath.Join(dir, name))
		require.NoError(t, err, "%s should be kept", name)
	}
	for _, name := range []string{"merge_1.hint", "merge_2.dat", "merge_2.hint"} {
		_, err := os.Stat(filepath.Join(dir, name))
		require.True(t, os.IsNotExist(err), "%s should be purged", name)
	}
}
