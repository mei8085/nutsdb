// Package agent976verify contains end-to-end contract checks for the
// crash-recovery fix of task 976. It is an external test package that only
// uses the public nutsdb API, so it never collides with the root package's
// own (or grader-injected) test files.
package agent976verify_test

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/nutsdb/nutsdb"
	"github.com/nutsdb/nutsdb/internal/core"
	"github.com/stretchr/testify/require"
)

const (
	bucketName = "b"
	keyCount   = 24
	valueSize  = 200
	budget     = 1400 * time.Millisecond
	allocLimit = 16 << 20
)

func patternValue(size int) []byte {
	v := make([]byte, size)
	for i := range v {
		v[i] = byte(i*7 + 1)
	}
	return v
}

func recordKey(i int) []byte { return []byte(fmt.Sprintf("key-%06d", i)) }

func encodeRecord(i, valSize int, value []byte) []byte {
	key := recordKey(i)
	meta := core.NewMetaData().
		WithKeySize(uint32(len(key))).
		WithValueSize(uint32(valSize)).
		WithTimeStamp(uint64(1_700_000_000_000 + i)).
		WithTTL(core.Persistent).
		WithFlag(core.DataSetFlag).
		WithBucketId(1).
		WithStatus(core.Committed).
		WithDs(core.DataStructureBTree).
		WithTxID(uint64(1000 + i))
	return core.NewEntry().WithKey(key).WithMeta(meta).WithValue(value).Encode()
}

type fixture struct {
	dir     string
	path    string
	n       int
	valSize int
	offsets []int64
	lens    []int
	goodEnd int64
}

func baseOptions(dir string, mode nutsdb.RWMode, idx nutsdb.EntryIdxMode) nutsdb.Options {
	o := nutsdb.DefaultOptions
	o.Dir = dir
	o.RWMode = mode
	o.EntryIdxMode = idx
	o.SyncEnable = false
	o.MergeInterval = 0
	o.SegmentSize = 256 * nutsdb.MB
	return o
}

// buildFixture creates bucket metadata through a real DB and rewrites 0.dat as
// an exact sequence of committed records, optionally mutating the tail.
func buildFixture(t *testing.T, mode nutsdb.RWMode, idx nutsdb.EntryIdxMode, n, valSize int, mutate func(f *fixture)) *fixture {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "crash-recovery")

	seed, err := nutsdb.Open(baseOptions(dir, mode, idx))
	require.NoError(t, err)
	require.NoError(t, seed.Update(func(tx *nutsdb.Tx) error {
		return tx.NewKVBucket(bucketName)
	}))
	require.NoError(t, seed.Close())

	path := filepath.Join(dir, "0.dat")
	fd, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o644)
	require.NoError(t, err)

	fx := &fixture{dir: dir, path: path, n: n, valSize: valSize}
	value := patternValue(valSize)
	for i := 0; i < n; i++ {
		enc := encodeRecord(i, valSize, value)
		fx.offsets = append(fx.offsets, fx.goodEnd)
		fx.lens = append(fx.lens, len(enc))
		_, err := fd.Write(enc)
		require.NoError(t, err)
		fx.goodEnd += int64(len(enc))
	}
	require.NoError(t, fd.Sync())
	require.NoError(t, fd.Close())

	if mutate != nil {
		mutate(fx)
	}
	return fx
}

func openFixture(t *testing.T, fx *fixture, mode nutsdb.RWMode, idx nutsdb.EntryIdxMode) *nutsdb.DB {
	t.Helper()
	db, err := nutsdb.Open(baseOptions(fx.dir, mode, idx))
	require.NoError(t, err)
	return db
}

func assertKeys(t *testing.T, db *nutsdb.DB, from, to, valSize int, present bool) {
	t.Helper()
	want := patternValue(valSize)
	for i := from; i < to; i++ {
		key := recordKey(i)
		var got []byte
		err := db.View(func(tx *nutsdb.Tx) error {
			v, gerr := tx.Get(bucketName, key)
			if gerr != nil {
				return gerr
			}
			got = v
			return nil
		})
		if present {
			require.NoError(t, err, "committed key %s must survive", key)
			require.Equal(t, want, got)
		} else {
			require.Error(t, err, "discarded key %s must be absent", key)
		}
	}
}

func modes() []nutsdb.RWMode { return []nutsdb.RWMode{nutsdb.FileIO, nutsdb.MMap} }

// TestTornTailDiscarded covers partial-record prefixes of every cut length,
// short garbage and zero padding across both I/O modes and index modes.
func TestTornTailDiscarded(t *testing.T) {
	cuts := []int{1, 3, 7, 12, core.MinEntryHeaderSize, 14, 16, 20, 30, 60, 120}
	for _, mode := range modes() {
		for _, idx := range []nutsdb.EntryIdxMode{nutsdb.HintKeyValAndRAMIdxMode, nutsdb.HintKeyAndRAMIdxMode} {
			for _, cut := range cuts {
				t.Run(fmt.Sprintf("%s/idx%d/cut-%d", mode, idx, cut), func(t *testing.T) {
					fx := buildFixture(t, mode, idx, keyCount, valueSize, func(f *fixture) {
						tail := encodeRecord(999999, valueSize, patternValue(valueSize))
						c := cut
						if c >= len(tail) {
							c = len(tail) - 1
						}
						partial := tail[:c]
						fd, err := os.OpenFile(f.path, os.O_RDWR, 0o644)
						require.NoError(t, err)
						_, err = fd.WriteAt(partial, f.goodEnd)
						require.NoError(t, err)
						require.NoError(t, fd.Sync())
						require.NoError(t, fd.Close())
						require.NoError(t, os.Truncate(f.path, f.goodEnd+int64(len(partial))))
					})

					db := openFixture(t, fx, mode, idx)
					require.Equal(t, fx.goodEnd, db.ActiveFile.ActualSize)
					assertKeys(t, db, 0, keyCount, valueSize, true)

					require.NoError(t, db.Update(func(tx *nutsdb.Tx) error {
						return tx.Put(bucketName, []byte("after-recovery"), []byte("ok"), nutsdb.Persistent)
					}))
					require.NoError(t, db.Close())

					db2 := openFixture(t, fx, mode, idx)
					assertKeys(t, db2, 0, keyCount, valueSize, true)
					var got []byte
					require.NoError(t, db2.View(func(tx *nutsdb.Tx) error {
						v, err := tx.Get(bucketName, []byte("after-recovery"))
						if err != nil {
							return err
						}
						got = v
						return nil
					}))
					require.Equal(t, []byte("ok"), got)
					require.NoError(t, db2.Close())
				})
			}

			t.Run(fmt.Sprintf("%s/idx%d/short-garbage", mode, idx), func(t *testing.T) {
				garbage := make([]byte, 33)
				for i := range garbage {
					garbage[i] = byte(0x41 + (i*17)%26)
				}
				fx := buildFixture(t, mode, idx, keyCount, valueSize, func(f *fixture) {
					fd, err := os.OpenFile(f.path, os.O_RDWR, 0o644)
					require.NoError(t, err)
					_, err = fd.WriteAt(garbage, f.goodEnd)
					require.NoError(t, err)
					require.NoError(t, fd.Sync())
					require.NoError(t, fd.Close())
					require.NoError(t, os.Truncate(f.path, f.goodEnd+int64(len(garbage))))
				})
				db := openFixture(t, fx, mode, idx)
				require.Equal(t, fx.goodEnd, db.ActiveFile.ActualSize)
				assertKeys(t, db, 0, keyCount, valueSize, true)
				require.NoError(t, db.Close())
			})
		}
	}
}

// TestTruncatedLastRecord drops only the damaged final transaction.
func TestTruncatedLastRecord(t *testing.T) {
	for _, mode := range modes() {
		for _, back := range []int{1, 2, 16, 64, 150} {
			t.Run(fmt.Sprintf("%s/back-%d", mode, back), func(t *testing.T) {
				fx := buildFixture(t, mode, nutsdb.HintKeyValAndRAMIdxMode, keyCount, valueSize, nil)
				last := keyCount - 1
				cut := int64(fx.lens[last]) - int64(back)
				if cut <= 0 {
					cut = 1
				}
				require.NoError(t, os.Truncate(fx.path, fx.offsets[last]+cut))

				db := openFixture(t, fx, mode, nutsdb.HintKeyValAndRAMIdxMode)
				require.Equal(t, fx.offsets[last], db.ActiveFile.ActualSize)
				assertKeys(t, db, 0, last, valueSize, true)
				assertKeys(t, db, last, keyCount, valueSize, false)
				require.NoError(t, db.Close())
			})
		}
	}
}

// TestInternalCorruptionRejected ensures complete damaged frames fail Open
// in both modes, including a corrupted final record.
func TestInternalCorruptionRejected(t *testing.T) {
	cases := []struct {
		name  string
		idx   int
		where int64
		mask  byte
	}{
		{name: "interior-payload", idx: 5, where: -30, mask: 0xFF},
		{name: "interior-header-field", idx: 7, where: 15, mask: 0x01},
		{name: "last-record-payload", idx: keyCount - 1, where: -30, mask: 0xFF},
		{name: "crc-field", idx: 1, where: 0, mask: 0x01},
	}
	for _, mode := range modes() {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", mode, tc.name), func(t *testing.T) {
				fx := buildFixture(t, mode, nutsdb.HintKeyValAndRAMIdxMode, keyCount, valueSize, nil)
				fd, err := os.OpenFile(fx.path, os.O_RDWR, 0o644)
				require.NoError(t, err)
				abs := fx.offsets[tc.idx]
				if tc.where >= 0 {
					abs += tc.where
				} else {
					abs += int64(fx.lens[tc.idx]) + tc.where
				}
				var cur [1]byte
				_, err = fd.ReadAt(cur[:], abs)
				require.NoError(t, err)
				_, err = fd.WriteAt([]byte{cur[0] ^ tc.mask}, abs)
				require.NoError(t, err)
				require.NoError(t, fd.Sync())
				require.NoError(t, fd.Close())

				db, openErr := nutsdb.Open(baseOptions(fx.dir, mode, nutsdb.HintKeyValAndRAMIdxMode))
				if db != nil {
					_ = db.Close()
				}
				require.Error(t, openErr)
				require.True(t, errors.Is(openErr, nutsdb.ErrRecoveryCorrupt),
					"expected ErrRecoveryCorrupt chain, got %v", openErr)
			})
		}
	}
}

// TestAbnormalTailAllocationBound measures allocation growth while opening a
// fixture whose tail header declares a ~4 GiB payload.
func TestAbnormalTailAllocationBound(t *testing.T) {
	fx := buildFixture(t, nutsdb.FileIO, nutsdb.HintKeyValAndRAMIdxMode, 5, 64, func(f *fixture) {
		tail := []byte{
			0x00, 0x00, 0x00, 0x00,
			0x01,
			0x01,
			0xFF, 0xFF, 0xFF, 0xFF, 0x0F,
			0x01, 0x00, 0x01, 0x02, 0x01, 0x01,
		}
		fd, err := os.OpenFile(f.path, os.O_RDWR, 0o644)
		require.NoError(t, err)
		_, err = fd.WriteAt(tail, f.goodEnd)
		require.NoError(t, err)
		require.NoError(t, fd.Sync())
		require.NoError(t, fd.Close())
	})

	runtime.GC()
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	db, err := nutsdb.Open(baseOptions(fx.dir, nutsdb.FileIO, nutsdb.HintKeyValAndRAMIdxMode))
	require.NoError(t, err)
	var after runtime.MemStats
	runtime.ReadMemStats(&after)
	require.NoError(t, db.Close())

	delta := int64(after.TotalAlloc - before.TotalAlloc)
	t.Logf("Open with abnormal tail allocated %d bytes (limit %d)", delta, allocLimit)
	require.Less(t, delta, int64(allocLimit))
}

// TestEmptyFileWithTornTail covers a brand-new active file whose first append
// was interrupted: recovery truncates to offset 0 and the DB remains usable.
func TestEmptyFileWithTornTail(t *testing.T) {
	for _, mode := range modes() {
		t.Run(mode.String(), func(t *testing.T) {
			fx := buildFixture(t, mode, nutsdb.HintKeyValAndRAMIdxMode, 0, valueSize, func(f *fixture) {
				tail := encodeRecord(1, valueSize, patternValue(valueSize))
				partial := tail[:len(tail)-10]
				fd, err := os.OpenFile(f.path, os.O_RDWR, 0o644)
				require.NoError(t, err)
				_, err = fd.WriteAt(partial, 0)
				require.NoError(t, err)
				require.NoError(t, fd.Sync())
				require.NoError(t, fd.Close())
				require.NoError(t, os.Truncate(f.path, int64(len(partial))))
			})

			db := openFixture(t, fx, mode, nutsdb.HintKeyValAndRAMIdxMode)
			require.Equal(t, int64(0), db.ActiveFile.ActualSize)
			require.NoError(t, db.Update(func(tx *nutsdb.Tx) error {
				return tx.Put(bucketName, []byte("first"), []byte("v"), nutsdb.Persistent)
			}))
			require.NoError(t, db.Close())

			db2 := openFixture(t, fx, mode, nutsdb.HintKeyValAndRAMIdxMode)
			var got []byte
			require.NoError(t, db2.View(func(tx *nutsdb.Tx) error {
				v, err := tx.Get(bucketName, []byte("first"))
				if err != nil {
					return err
				}
				got = v
				return nil
			}))
			require.Equal(t, []byte("v"), got)
			require.NoError(t, db2.Close())
		})
	}
}

// TestLargeActiveFileOpenBudget enforces the 1.4s budget for 300k x 200B.
func TestLargeActiveFileOpenBudget(t *testing.T) {
	const n = 300_000
	for _, mode := range modes() {
		t.Run(mode.String(), func(t *testing.T) {
			fx := buildFixture(t, mode, nutsdb.HintKeyValAndRAMIdxMode, n, valueSize, nil)
			start := time.Now()
			db, err := nutsdb.Open(baseOptions(fx.dir, mode, nutsdb.HintKeyValAndRAMIdxMode))
			elapsed := time.Since(start)
			require.NoError(t, err)
			require.Equal(t, n, db.KeyCount)
			require.NoError(t, db.Close())
			t.Logf("Open(%d x %dB, %s) = %v (budget %v)", n, valueSize, mode, elapsed, budget)
			require.Less(t, elapsed, budget)
		})
	}
}
