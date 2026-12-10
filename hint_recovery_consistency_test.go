// Copyright 2026 The nutsdb Author. All rights reserved.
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

package nutsdb

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/nutsdb/nutsdb/internal/testutils"
	"github.com/stretchr/testify/require"
)

// hintConsistencyOpts builds fast, deterministic options for hint recovery
// consistency tests. SyncEnable is off because these tests exercise recovery
// semantics rather than fsync durability.
func hintConsistencyOpts(dir string, mergeV2 bool, idxMode EntryIdxMode) Options {
	opts := DefaultOptions
	opts.Dir = dir
	opts.SegmentSize = 64 * KB
	opts.EnableHintFile = true
	opts.EnableMergeV2 = mergeV2
	opts.EntryIdxMode = idxMode
	opts.SyncEnable = false
	return opts
}

func hintGet(t *testing.T, db *DB, bucket string, key, want []byte) error {
	t.Helper()
	return db.View(func(tx *Tx) error {
		val, err := tx.Get(bucket, key)
		if err != nil {
			return err
		}
		if want != nil && string(val) != string(want) {
			return fmt.Errorf("value mismatch for key %q: got %q want %q", key, val, want)
		}
		return nil
	})
}

// reopenHintAndCompareNoHint opens the directory once with hint acceleration
// enabled and once with it disabled, asserting that both recover the same
// valid record count. It returns the hint-mode count.
func reopenHintAndCompareNoHint(t *testing.T, opts Options, wantCount int64) int64 {
	t.Helper()

	db, err := Open(opts)
	require.NoError(t, err)
	hintCount, err := db.getRecordCount()
	require.NoError(t, err)
	require.Equal(t, wantCount, hintCount, "hint recovery record count")
	require.NoError(t, db.Close())

	noHintOpts := opts
	noHintOpts.EnableHintFile = false
	db, err = Open(noHintOpts)
	require.NoError(t, err)
	noHintCount, err := db.getRecordCount()
	require.NoError(t, err)
	require.Equal(t, wantCount, noHintCount, "data-log-only recovery record count")
	require.NoError(t, db.Close())

	return hintCount
}

// TestHintRecovery_MergeWriteRestartConsistency reproduces the stale-read bug:
// merge -> continue writing (updates + brand new keys) -> close -> restart with
// hints. Hint recovery must replay the data-log tail and return exactly the same
// dataset/count as a hint-less scan, for both merge modes and both index modes.
func TestHintRecovery_MergeWriteRestartConsistency(t *testing.T) {
	for _, mergeV2 := range []bool{false, true} {
		for _, idxMode := range []EntryIdxMode{HintKeyValAndRAMIdxMode, HintKeyAndRAMIdxMode} {
			name := fmt.Sprintf("mergeV2=%v/idxMode=%d", mergeV2, idxMode)
			t.Run(name, func(t *testing.T) {
				dir := filepath.Join(t.TempDir(), "hint-merge-write-restart")
				opts := hintConsistencyOpts(dir, mergeV2, idxMode)
				const bucket = "bucket"

				db, err := Open(opts)
				require.NoError(t, err)
				txCreateBucket(t, db, DataStructureBTree, bucket, nil)

				const n = 2000
				for i := 0; i < n; i++ {
					txPut(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
				}
				for i := 0; i < n/4; i++ {
					txDel(t, db, bucket, testutils.GetTestBytes(i), nil)
				}
				require.NoError(t, db.Merge())

				// Post-merge writes: overwrite every surviving key with a new value
				// and add keys that did not exist at hint-snapshot time.
				for i := n / 4; i < n; i++ {
					newVal := append([]byte("newval-"), testutils.GetTestBytes(i)...)
					txPut(t, db, bucket, testutils.GetTestBytes(i), newVal, Persistent, nil, nil)
				}
				const extra = 100
				for i := n; i < n+extra; i++ {
					txPut(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
				}
				require.NoError(t, db.Close())

				const wantCount = int64(3*n/4 + extra)
				reopenHintAndCompareNoHint(t, opts, wantCount)

				// Full value verification through the hint-recovered database.
				db, err = Open(opts)
				require.NoError(t, err)
				defer func() { require.NoError(t, db.Close()) }()

				for i := n / 4; i < n; i++ {
					want := append([]byte("newval-"), testutils.GetTestBytes(i)...)
					require.NoError(t, hintGet(t, db, bucket, testutils.GetTestBytes(i), want),
						"updated key %d must read its post-merge value", i)
				}
				for i := n; i < n+extra; i++ {
					require.NoError(t, hintGet(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i)),
						"post-merge new key %d must be recovered", i)
				}
				for i := 0; i < n/4; i++ {
					err := hintGet(t, db, bucket, testutils.GetTestBytes(i), nil)
					require.ErrorIs(t, err, ErrKeyNotFound, "pre-merge deleted key %d must stay absent", i)
				}
			})
		}
	}
}

// TestHintRecovery_RemergeAfterHintRestart reproduces the data-loss bug: after a
// hint-based restart, merging again must still be able to identify and rewrite
// every live entry (hint records carry the real TxID/timestamp now) and a later
// restart must preserve the whole dataset.
func TestHintRecovery_RemergeAfterHintRestart(t *testing.T) {
	for _, mergeV2 := range []bool{false, true} {
		for _, idxMode := range []EntryIdxMode{HintKeyValAndRAMIdxMode, HintKeyAndRAMIdxMode} {
			name := fmt.Sprintf("mergeV2=%v/idxMode=%d", mergeV2, idxMode)
			t.Run(name, func(t *testing.T) {
				dir := filepath.Join(t.TempDir(), "hint-remerge-after-restart")
				opts := hintConsistencyOpts(dir, mergeV2, idxMode)
				const bucket = "bucket"

				db, err := Open(opts)
				require.NoError(t, err)
				txCreateBucket(t, db, DataStructureBTree, bucket, nil)

				const n = 2000
				for i := 0; i < n; i++ {
					txPut(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
				}
				for i := 0; i < n/4; i++ {
					txDel(t, db, bucket, testutils.GetTestBytes(i), nil)
				}
				require.NoError(t, db.Merge())

				// A small post-merge update set whose newest versions live in the
				// data-log tail that the hint snapshot does not cover.
				const updated = 50
				for i := n / 4; i < n/4+updated; i++ {
					txPut(t, db, bucket, testutils.GetTestBytes(i), append([]byte("v2-"), testutils.GetTestBytes(i)...), Persistent, nil, nil)
				}
				require.NoError(t, db.Close())

				// Restart via hints, then merge again while running from hint state.
				db, err = Open(opts)
				require.NoError(t, err)
				require.NoError(t, db.Merge())
				require.NoError(t, db.Close())

				const wantCount = int64(3 * n / 4)
				reopenHintAndCompareNoHint(t, opts, wantCount)

				db, err = Open(opts)
				require.NoError(t, err)
				defer func() { require.NoError(t, db.Close()) }()

				for i := n / 4; i < n; i++ {
					var want []byte
					if i < n/4+updated {
						want = append([]byte("v2-"), testutils.GetTestBytes(i)...)
					} else {
						want = testutils.GetTestBytes(i)
					}
					require.NoError(t, hintGet(t, db, bucket, testutils.GetTestBytes(i), want),
						"cold/live key %d must survive the second merge", i)
				}
				for i := 0; i < n/4; i++ {
					err := hintGet(t, db, bucket, testutils.GetTestBytes(i), nil)
					require.ErrorIs(t, err, ErrKeyNotFound)
				}
			})
		}
	}
}

// corruptAllHints applies the given corruption to every hint file in dir.
func corruptAllHints(t *testing.T, dir string, kind string) {
	t.Helper()
	hints, err := filepath.Glob(filepath.Join(dir, "*.hint"))
	require.NoError(t, err)
	require.NotEmpty(t, hints, "expected hint files to exist")
	for _, hp := range hints {
		st, err := os.Stat(hp)
		require.NoError(t, err)
		switch kind {
		case "truncate-half":
			require.NoError(t, os.Truncate(hp, st.Size()/2))
		case "truncate-head":
			require.NoError(t, os.Truncate(hp, 16))
		case "garbage":
			buf := make([]byte, 256)
			for i := range buf {
				buf[i] = 0xff
			}
			require.NoError(t, os.WriteFile(hp, buf, 0o644))
		default:
			t.Fatalf("unknown corruption kind %q", kind)
		}
	}
}

// TestHintRecovery_CorruptedHintFallback ensures a damaged hint is ignored
// completely (no partial index/count pollution) and the data log alone rebuilds
// the exact dataset and counters, for both merge modes.
func TestHintRecovery_CorruptedHintFallback(t *testing.T) {
	for _, mergeV2 := range []bool{false, true} {
		for _, kind := range []string{"truncate-half", "truncate-head", "garbage"} {
			name := fmt.Sprintf("mergeV2=%v/corrupt=%s", mergeV2, kind)
			t.Run(name, func(t *testing.T) {
				dir := filepath.Join(t.TempDir(), "hint-corrupt-fallback")
				opts := hintConsistencyOpts(dir, mergeV2, HintKeyAndRAMIdxMode)
				const bucket = "bucket"

				db, err := Open(opts)
				require.NoError(t, err)
				txCreateBucket(t, db, DataStructureBTree, bucket, nil)

				const n = 3000
				for i := 0; i < n; i++ {
					txPut(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
				}
				require.NoError(t, db.Merge())
				require.NoError(t, db.Close())

				corruptAllHints(t, dir, kind)

				// Corrupted-hint reopen must succeed and match a no-hint recovery,
				// including the internal processed-entry counter.
				db, err = Open(opts)
				require.NoError(t, err)
				hintCount, err := db.getRecordCount()
				require.NoError(t, err)
				require.Equal(t, int64(n), hintCount)
				require.Equal(t, n, db.KeyCount, "partial hint must not double-count entries")
				for i := 0; i < n; i += 37 {
					require.NoError(t, hintGet(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i)))
				}
				require.NoError(t, db.Close())

				noHintOpts := opts
				noHintOpts.EnableHintFile = false
				db, err = Open(noHintOpts)
				require.NoError(t, err)
				noHintCount, err := db.getRecordCount()
				require.NoError(t, err)
				require.Equal(t, int64(n), noHintCount)
				require.Equal(t, n, db.KeyCount)
				require.NoError(t, db.Close())
			})
		}
	}
}

// TestHintRecovery_MixedDataStructures exercises Set/List/SortedSet (plus
// BTree) through the stale-tail, re-merge and corruption paths so the index
// rebuild semantics stay consistent for every data structure and both merge
// modes.
func TestHintRecovery_MixedDataStructures(t *testing.T) {
	for _, mergeV2 := range []bool{false, true} {
		t.Run(fmt.Sprintf("mergeV2=%v", mergeV2), func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "hint-mixed-ds-consistency")
			opts := hintConsistencyOpts(dir, mergeV2, HintKeyAndRAMIdxMode)

			const btreeBucket = "bucket_btree"
			const setBucket = "bucket_set"
			const listBucket = "bucket_list"
			const zsetBucket = "bucket_zset"
			db, err := Open(opts)
			require.NoError(t, err)
			txCreateBucket(t, db, DataStructureBTree, btreeBucket, nil)
			txCreateBucket(t, db, DataStructureSet, setBucket, nil)
			txCreateBucket(t, db, DataStructureList, listBucket, nil)
			txCreateBucket(t, db, DataStructureSortedSet, zsetBucket, nil)

			btreeKey := func(i int) []byte { return testutils.GetTestBytes(i) }
			member := func(i int) []byte { return testutils.GetTestBytes(i) }
			setKey := testutils.GetTestBytes(0)
			listKey := testutils.GetTestBytes(0)
			zsetKey := testutils.GetTestBytes(0)

			for i := 0; i < 1000; i++ {
				txPut(t, db, btreeBucket, btreeKey(i), member(i), Persistent, nil, nil)
			}
			for i := 0; i < 200; i++ {
				txDel(t, db, btreeBucket, btreeKey(i), nil)
			}
			for i := 0; i < 1000; i++ {
				txSAdd(t, db, setBucket, setKey, member(i), nil, nil)
			}
			for i := 0; i < 200; i++ {
				txSRem(t, db, setBucket, setKey, member(i), nil)
			}
			for i := 0; i < 500; i++ {
				txPush(t, db, listBucket, listKey, member(i), true, nil, nil)
			}
			for i := 0; i < 100; i++ {
				txPop(t, db, listBucket, listKey, member(i), nil, false)
			}
			for i := 0; i < 300; i++ {
				txZAdd(t, db, zsetBucket, zsetKey, member(i), float64(i), nil, nil)
			}
			for i := 0; i < 50; i++ {
				txZRem(t, db, zsetBucket, zsetKey, member(i), nil)
			}

			require.NoError(t, db.Merge())

			// Post-merge mutations across all data structures.
			for i := 200; i < 300; i++ {
				txPut(t, db, btreeBucket, btreeKey(i), append([]byte("new-"), member(i)...), Persistent, nil, nil)
			}
			for i := 1000; i < 1050; i++ {
				txPut(t, db, btreeBucket, btreeKey(i), member(i), Persistent, nil, nil)
			}
			for i := 1000; i < 1050; i++ {
				txSAdd(t, db, setBucket, setKey, member(i), nil, nil)
			}
			for i := 200; i < 250; i++ {
				txSRem(t, db, setBucket, setKey, member(i), nil)
			}
			for i := 1000; i < 1050; i++ {
				txPush(t, db, listBucket, listKey, member(i), true, nil, nil)
			}
			txZAdd(t, db, zsetBucket, zsetKey, member(200), 999.0, nil, nil)
			for i := 1000; i < 1050; i++ {
				txZAdd(t, db, zsetBucket, zsetKey, member(i), float64(i), nil, nil)
			}
			for i := 50; i < 100; i++ {
				txZRem(t, db, zsetBucket, zsetKey, member(i), nil)
			}
			require.NoError(t, db.Close())

			verifyMixedDS := func(t *testing.T, db *DB) {
				t.Helper()
				// BTree: updated + new + deleted.
				for i := 200; i < 300; i++ {
					require.NoError(t, hintGet(t, db, btreeBucket, btreeKey(i), append([]byte("new-"), member(i)...)))
				}
				for i := 1000; i < 1050; i++ {
					require.NoError(t, hintGet(t, db, btreeBucket, btreeKey(i), member(i)))
				}
				for i := 0; i < 200; i++ {
					require.ErrorIs(t, hintGet(t, db, btreeBucket, btreeKey(i), nil), ErrKeyNotFound)
				}
				// Set membership.
				for i := 250; i < 1000; i++ {
					txSIsMember(t, db, setBucket, setKey, member(i), true)
				}
				for i := 0; i < 250; i++ {
					txSIsMember(t, db, setBucket, setKey, member(i), false)
				}
				for i := 1000; i < 1050; i++ {
					txSIsMember(t, db, setBucket, setKey, member(i), true)
				}
				// List: 500 pushed - 100 popped + 50 pushed = 450 items.
				txLRange(t, db, listBucket, listKey, 0, -1, 450, nil, nil)
				// SortedSet scores.
				txZScore(t, db, zsetBucket, zsetKey, member(200), 999.0, nil)
				for i := 100; i < 200; i++ {
					txZScore(t, db, zsetBucket, zsetKey, member(i), float64(i), nil)
				}
				for i := 250; i < 300; i++ {
					txZScore(t, db, zsetBucket, zsetKey, member(i), float64(i), nil)
				}
				for i := 0; i < 100; i++ {
					txZScore(t, db, zsetBucket, zsetKey, member(i), 0, ErrSortedSetMemberNotExist)
				}
				for i := 1000; i < 1050; i++ {
					txZScore(t, db, zsetBucket, zsetKey, member(i), float64(i), nil)
				}
			}

			// First hint restart after stale-tail writes.
			db, err = Open(opts)
			require.NoError(t, err)
			verifyMixedDS(t, db)
			countWithHint, err := db.getRecordCount()
			require.NoError(t, err)
			require.NoError(t, db.Close())

			// Re-merge from hint-recovered state and restart again.
			db, err = Open(opts)
			require.NoError(t, err)
			require.NoError(t, db.Merge())
			require.NoError(t, db.Close())

			db, err = Open(opts)
			require.NoError(t, err)
			verifyMixedDS(t, db)
			countAfterSecondMerge, err := db.getRecordCount()
			require.NoError(t, err)
			require.Equal(t, countWithHint, countAfterSecondMerge, "count must be stable across re-merge")
			require.NoError(t, db.Close())

			// Corrupt every hint and recover purely from the data logs.
			corruptAllHints(t, dir, "truncate-half")
			db, err = Open(opts)
			require.NoError(t, err)
			verifyMixedDS(t, db)
			countCorrupt, err := db.getRecordCount()
			require.NoError(t, err)
			require.Equal(t, countWithHint, countCorrupt, "corrupt-hint fallback count must match")
			require.NoError(t, db.Close())

			noHintOpts := opts
			noHintOpts.EnableHintFile = false
			db, err = Open(noHintOpts)
			require.NoError(t, err)
			countNoHint, err := db.getRecordCount()
			require.NoError(t, err)
			require.Equal(t, countWithHint, countNoHint)
			require.NoError(t, db.Close())
		})
	}
}

// TestHintRecovery_TruncatedHintCleanPrefix truncates each hint at an exact
// entry boundary (a valid but incomplete prefix). Recovery must accept the
// prefix, anchor the snapshot end and replay the missing data-log suffix,
// yielding the same dataset and counters as a full scan.
func TestHintRecovery_TruncatedHintCleanPrefix(t *testing.T) {
	for _, mergeV2 := range []bool{false, true} {
		t.Run(fmt.Sprintf("mergeV2=%v", mergeV2), func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "hint-clean-prefix-trunc")
			opts := hintConsistencyOpts(dir, mergeV2, HintKeyAndRAMIdxMode)
			const bucket = "bucket"

			db, err := Open(opts)
			require.NoError(t, err)
			txCreateBucket(t, db, DataStructureBTree, bucket, nil)

			const n = 2000
			for i := 0; i < n; i++ {
				txPut(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
			}
			require.NoError(t, db.Merge())
			require.NoError(t, db.Close())

			hints, err := filepath.Glob(filepath.Join(dir, "*.hint"))
			require.NoError(t, err)
			require.NotEmpty(t, hints)
			for _, hp := range hints {
				reader := &HintFileReader{}
				require.NoError(t, reader.Open(hp))
				var encodedSizes []int
				var total int
				for {
					he, rerr := reader.Read()
					if rerr != nil {
						break
					}
					l := len(he.Encode())
					encodedSizes = append(encodedSizes, l)
					total += l
				}
				require.NoError(t, reader.Close())
				require.NotEmpty(t, encodedSizes)

				// Keep only the first half of the entries at an exact boundary.
				keep := len(encodedSizes) / 2
				if keep < 1 {
					keep = 1
				}
				cut := 0
				for i := 0; i < keep; i++ {
					cut += encodedSizes[i]
				}
				st, statErr := os.Stat(hp)
				require.NoError(t, statErr)
				require.Less(t, cut, int(st.Size()))
				require.Equal(t, total, int(st.Size()), "encoded hint size must match file size")
				require.NoError(t, os.Truncate(hp, int64(cut)))
			}

			db, err = Open(opts)
			require.NoError(t, err)
			cnt, err := db.getRecordCount()
			require.NoError(t, err)
			require.Equal(t, int64(n), cnt)
			require.Equal(t, n, db.KeyCount)
			for i := 0; i < n; i += 53 {
				require.NoError(t, hintGet(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i)))
			}
			require.NoError(t, db.Close())

			noHintOpts := opts
			noHintOpts.EnableHintFile = false
			db, err = Open(noHintOpts)
			require.NoError(t, err)
			cntNH, err := db.getRecordCount()
			require.NoError(t, err)
			require.Equal(t, int64(n), cntNH)
			require.NoError(t, db.Close())
		})
	}
}

// TestHintRecovery_BogusAnchorPosition ensures a well-formed but semantically
// broken hint (last entry points far beyond the data file) does not panic Open
// and triggers a clean full data-log recovery for that file.
func TestHintRecovery_BogusAnchorPosition(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "hint-bogus-anchor")
	opts := hintConsistencyOpts(dir, false, HintKeyAndRAMIdxMode)
	const bucket = "bucket"

	db, err := Open(opts)
	require.NoError(t, err)
	txCreateBucket(t, db, DataStructureBTree, bucket, nil)

	const n = 1500
	for i := 0; i < n; i++ {
		txPut(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
	}
	require.NoError(t, db.Merge())
	require.NoError(t, db.Close())

	hints, err := filepath.Glob(filepath.Join(dir, "*.hint"))
	require.NoError(t, err)
	require.NotEmpty(t, hints)

	// Overwrite one hint with a single decodable entry whose DataPos is far
	// outside its data file.
	bogus := &HintEntry{
		BucketId:  1,
		KeySize:   uint32(len([]byte("bogus-key"))),
		ValueSize: 8,
		Timestamp: 123,
		Flag:      DataSetFlag,
		Status:    Committed,
		Ds:        DataStructureBTree,
		DataPos:   1_000_000_000,
		FileID:    1,
		TxID:      42,
		Key:       []byte("bogus-key"),
	}
	w := &HintFileWriter{}
	require.NoError(t, w.Create(hints[0]))
	require.NoError(t, w.Write(bogus))
	require.NoError(t, w.Close())

	// Must open without panicking and recover the full dataset from the logs.
	db, err = Open(opts)
	require.NoError(t, err)
	cnt, err := db.getRecordCount()
	require.NoError(t, err)
	require.Equal(t, int64(n), cnt)
	for i := 0; i < n; i += 41 {
		require.NoError(t, hintGet(t, db, bucket, testutils.GetTestBytes(i), testutils.GetTestBytes(i)))
	}
	require.NoError(t, db.Close())
}

// TestHintRecovery_CorruptHintFallback100kPerformance verifies the acceptance
// budget: a 100k-key database whose hints are corrupted must reopen via the
// data-log fallback in under 700ms on the reference environment.
func TestHintRecovery_CorruptHintFallback100kPerformance(t *testing.T) {
	if testing.Short() {
		t.Skip("performance test skipped in -short mode")
	}

	dir := filepath.Join(t.TempDir(), "hint-corrupt-100k-perf")
	opts := hintConsistencyOpts(dir, false, HintKeyAndRAMIdxMode)
	opts.SegmentSize = 64 * KB // maximise file/entry syscall count for the fallback

	db, err := Open(opts)
	require.NoError(t, err)
	txCreateBucket(t, db, DataStructureBTree, "bucket", nil)

	const n = 100000
	for i := 0; i < n; i++ {
		txPut(t, db, "bucket", testutils.GetTestBytes(i), testutils.GetTestBytes(i), Persistent, nil, nil)
	}
	require.NoError(t, db.Merge())
	require.NoError(t, db.Close())

	corruptAllHints(t, dir, "truncate-head")

	start := time.Now()
	db, err = Open(opts)
	elapsed := time.Since(start)
	require.NoError(t, err)
	count, err := db.getRecordCount()
	require.NoError(t, err)
	require.Equal(t, int64(n), count)
	require.Equal(t, n, db.KeyCount)
	require.NoError(t, db.Close())

	t.Logf("100k-key corrupt-hint fallback reopen took %v (budget 700ms)", elapsed)
	require.Less(t, elapsed, 700*time.Millisecond, "corrupt-hint fallback reopen must stay within 700ms")
}
