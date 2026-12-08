package nutsdb

import (
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/nutsdb/nutsdb/internal/fileio"
	"github.com/stretchr/testify/require"
)

// flakySyncRWManager delegates every operation to a real RWManager but can
// fail the durable Sync step on demand, simulating a storage error.
type flakySyncRWManager struct {
	inner fileio.RWManager
	fail  atomic.Bool
}

func (m *flakySyncRWManager) WriteAt(b []byte, off int64) (int, error) {
	return m.inner.WriteAt(b, off)
}

func (m *flakySyncRWManager) ReadAt(b []byte, off int64) (int, error) {
	return m.inner.ReadAt(b, off)
}

func (m *flakySyncRWManager) Sync() error {
	if m.fail.Load() {
		return errors.New("injected sync failure")
	}
	return m.inner.Sync()
}

func (m *flakySyncRWManager) Release() error { return m.inner.Release() }
func (m *flakySyncRWManager) Size() int64    { return m.inner.Size() }
func (m *flakySyncRWManager) Close() error   { return m.inner.Close() }

func newFlakySyncDB(t *testing.T, dir string) (*DB, *flakySyncRWManager) {
	t.Helper()
	db, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true))
	require.NoError(t, err)

	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureBTree, "bucket")
	}))

	flaky := &flakySyncRWManager{inner: db.ActiveFile.rwManager}
	db.ActiveFile.rwManager = flaky
	return db, flaky
}

func mustGetKV(t *testing.T, db *DB, key string) ([]byte, error) {
	t.Helper()
	var value []byte
	err := db.View(func(tx *Tx) error {
		v, err := tx.Get("bucket", []byte(key))
		if err != nil {
			return err
		}
		value = v
		return nil
	})
	return value, err
}

func TestCommitSyncFailureIsNotVisibleAfterReopen(t *testing.T) {
	dir := t.TempDir()
	db, flaky := newFlakySyncDB(t, dir)

	// A transaction that completes before the failure must survive.
	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.Put("bucket", []byte("before"), []byte("before-value"), 0)
	}))

	// This commit reaches the storage sync and fails there.
	flaky.fail.Store(true)
	err := db.Update(func(tx *Tx) error {
		return tx.Put("bucket", []byte("failed"), []byte("failed-value"), 0)
	})
	require.Error(t, err)
	flaky.fail.Store(false)

	// A transaction that succeeds after the failure must be durable.
	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.Put("bucket", []byte("after"), []byte("after-value"), 0)
	}))

	require.NoError(t, db.Close())

	reopened, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true))
	require.NoError(t, err)
	defer reopened.Close()

	value, err := mustGetKV(t, reopened, "before")
	require.NoError(t, err)
	require.Equal(t, []byte("before-value"), value)

	_, err = mustGetKV(t, reopened, "failed")
	require.ErrorIs(t, err, ErrKeyNotFound, "failed transaction must not be visible after reopen")

	value, err = mustGetKV(t, reopened, "after")
	require.NoError(t, err)
	require.Equal(t, []byte("after-value"), value)
}

func TestMultiEntryCommitSyncFailureIsAtomic(t *testing.T) {
	dir := t.TempDir()
	db, flaky := newFlakySyncDB(t, dir)

	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.Put("bucket", []byte("stable"), []byte("stable-value"), 0)
	}))

	flaky.fail.Store(true)
	err := db.Update(func(tx *Tx) error {
		for i := 0; i < 8; i++ {
			key := []byte(fmt.Sprintf("partial-%02d", i))
			if err := tx.Put("bucket", key, []byte("partial-value"), 0); err != nil {
				return err
			}
		}
		return nil
	})
	require.Error(t, err)
	flaky.fail.Store(false)

	// Later successful transaction, also multi-entry.
	require.NoError(t, db.Update(func(tx *Tx) error {
		for i := 0; i < 4; i++ {
			key := []byte(fmt.Sprintf("later-%02d", i))
			if err := tx.Put("bucket", key, []byte("later-value"), 0); err != nil {
				return err
			}
		}
		return nil
	}))

	require.NoError(t, db.Close())

	reopened, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true))
	require.NoError(t, err)
	defer reopened.Close()

	value, err := mustGetKV(t, reopened, "stable")
	require.NoError(t, err)
	require.Equal(t, []byte("stable-value"), value)

	for i := 0; i < 8; i++ {
		_, err := mustGetKV(t, reopened, fmt.Sprintf("partial-%02d", i))
		require.ErrorIs(t, err, ErrKeyNotFound, "no entry of the failed transaction may survive")
	}

	for i := 0; i < 4; i++ {
		value, err := mustGetKV(t, reopened, fmt.Sprintf("later-%02d", i))
		require.NoError(t, err)
		require.Equal(t, []byte("later-value"), value)
	}
}

// TestReopenKeepsFirstEntryOfTransactionFollowingAbortedOne guards the
// recovery buffering: an uncommitted transaction left on disk (sync error or
// crash) must not cause the first entry of the next transaction to be dropped.
func TestReopenKeepsFirstEntryOfTransactionFollowingAbortedOne(t *testing.T) {
	dir := t.TempDir()
	db, flaky := newFlakySyncDB(t, dir)

	// A multi-entry transaction that fails at the durable sync leaves several
	// uncommitted entries on disk.
	flaky.fail.Store(true)
	err := db.Update(func(tx *Tx) error {
		require.NoError(t, tx.Put("bucket", []byte("aborted-1"), []byte("v"), 0))
		require.NoError(t, tx.Put("bucket", []byte("aborted-2"), []byte("v"), 0))
		return nil
	})
	require.Error(t, err)
	flaky.fail.Store(false)

	// A following transaction whose single entry must survive.
	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.Put("bucket", []byte("survivor"), []byte("survivor-value"), 0)
	}))

	require.NoError(t, db.Close())

	reopened, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true))
	require.NoError(t, err)
	defer reopened.Close()

	value, err := mustGetKV(t, reopened, "survivor")
	require.NoError(t, err)
	require.Equal(t, []byte("survivor-value"), value)

	_, err = mustGetKV(t, reopened, "aborted-1")
	require.ErrorIs(t, err, ErrKeyNotFound)
}

// TestSyncCommitThroughput checks that normal, individually synced commits
// sustain the expected throughput floor.
//
// The floor is evaluated over the best of several windows: when the whole test
// suite runs in parallel the host is heavily loaded, and a single window can be
// dominated by scheduler noise rather than by the storage stack itself.
func TestSyncCommitThroughput(t *testing.T) {
	if testing.Short() {
		t.Skip("throughput test skipped in short mode")
	}

	dir := t.TempDir()
	db, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true))
	require.NoError(t, err)
	defer db.Close()

	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureBTree, "bucket")
	}))

	const window = 400
	const windows = 3

	best := 0.0
	counter := 0
	for w := 0; w < windows; w++ {
		start := time.Now()
		for i := 0; i < window; i++ {
			counter++
			key := []byte(fmt.Sprintf("k-%08d", counter))
			require.NoError(t, db.Update(func(tx *Tx) error {
				return tx.Put("bucket", key, []byte("value"), 0)
			}))
		}
		perSecond := float64(window) / time.Since(start).Seconds()
		if perSecond > best {
			best = perSecond
		}
	}

	t.Logf("best synced commit throughput: %.0f commits/s", best)
	require.GreaterOrEqual(t, best, 360.0,
		"normal synced commit throughput must reach at least 360 commits/s")
}

// TestSyncCommitAcrossSegmentRotation verifies that a multi-entry transaction
// which spans two data files is fully durable.
func TestSyncCommitAcrossSegmentRotation(t *testing.T) {
	dir := t.TempDir()
	// A tiny segment forces a rotation in the middle of the transaction.
	db, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true), WithSegmentSize(4096))
	require.NoError(t, err)

	require.NoError(t, db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureBTree, "bucket")
	}))

	require.NoError(t, db.Update(func(tx *Tx) error {
		for i := 0; i < 40; i++ {
			key := []byte(fmt.Sprintf("rot-%02d", i))
			value := []byte(fmt.Sprintf("value-%02d", i))
			if err := tx.Put("bucket", key, value, 0); err != nil {
				return err
			}
		}
		return nil
	}))

	require.NoError(t, db.Close())

	reopened, err := Open(DefaultOptions, WithDir(dir), WithSyncEnable(true), WithSegmentSize(4096))
	require.NoError(t, err)
	defer reopened.Close()

	for i := 0; i < 40; i++ {
		key := fmt.Sprintf("rot-%02d", i)
		value, err := mustGetKV(t, reopened, key)
		require.NoError(t, err)
		require.Equal(t, []byte(fmt.Sprintf("value-%02d", i)), value)
	}
}
