package nutsdb

import (
	"bytes"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/nutsdb/nutsdb/internal/core"
)

// Repro 1: multi-entry transaction loses entries (only last entry is Committed)
func TestMergeV2PreservesMultiEntryTransactions(t *testing.T) {
	dir := t.TempDir()
	opts := DefaultOptions
	opts.Dir = dir
	opts.SegmentSize = 4 * 1024
	opts.EnableMergeV2 = true
	opts.EnableHintFile = true
	opts.RWMode = FileIO

	db, err := Open(opts)
	if err != nil {
		t.Fatalf("open: %v", err)
	}

	bucket := "b"
	if err := db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureBTree, bucket)
	}); err != nil {
		t.Fatalf("bucket: %v", err)
	}

	// single tx with multiple entries, repeated to create many files
	for round := 0; round < 50; round++ {
		if err := db.Update(func(tx *Tx) error {
			for j := 0; j < 5; j++ {
				key := []byte(fmt.Sprintf("k-%02d-%02d", round, j))
				val := []byte(fmt.Sprintf("v-%02d-%02d", round, j))
				if err := tx.Put(bucket, key, val, Persistent); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			t.Fatalf("put round %d: %v", round, err)
		}
	}

	userIDs, _, _ := enumerateDataFileIDs(dir)
	t.Logf("user data files before merge: %d", len(userIDs))

	if err := db.Merge(); err != nil {
		t.Fatalf("merge: %v", err)
	}

	if err := db.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	db, err = Open(opts)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer db.Close()

	missing := 0
	for round := 0; round < 50; round++ {
		for j := 0; j < 5; j++ {
			key := []byte(fmt.Sprintf("k-%02d-%02d", round, j))
			want := []byte(fmt.Sprintf("v-%02d-%02d", round, j))
			var got []byte
			if err := db.View(func(tx *Tx) error {
				v, err := tx.Get(bucket, key)
				if err != nil {
					return err
				}
				got = v
				return nil
			}); err != nil {
				t.Errorf("missing key %s: %v", key, err)
				missing++
				continue
			}
			if !bytes.Equal(got, want) {
				t.Errorf("key %s: got %q want %q", key, got, want)
			}
		}
	}
	t.Logf("missing entries after reopen: %d / 250", missing)
}

// Repro 2: Set member removed during merge resurrects after reopen
func TestMergeV2SetRemoveStaysRemovedAfterReopen(t *testing.T) {
	dir := t.TempDir()
	opts := DefaultOptions
	opts.Dir = dir
	opts.SegmentSize = 8 * 1024
	opts.EnableMergeV2 = true
	opts.EnableHintFile = true
	opts.RWMode = FileIO

	db, err := Open(opts)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer func() {
		if db != nil {
			_ = db.Close()
		}
	}()

	bucket := "setb"
	if err := db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureSet, bucket)
	}); err != nil {
		t.Fatalf("bucket: %v", err)
	}

	targetKey := []byte("s1")
	members := [][]byte{[]byte("m1"), []byte("m2"), []byte("m3")}
	if err := db.Update(func(tx *Tx) error {
		return tx.SAdd(bucket, targetKey, members...)
	}); err != nil {
		t.Fatalf("sadd: %v", err)
	}

	filler := bytes.Repeat([]byte("f"), 600)
	for i := 0; i < 30; i++ {
		if err := db.Update(func(tx *Tx) error {
			return tx.SAdd(bucket, []byte(fmt.Sprintf("fill-%02d", i)), append(append([]byte(nil), filler...), byte(i)))
		}); err != nil {
			t.Fatalf("fill: %v", err)
		}
	}

	job := &mergeV2Job{db: db}
	if err := job.prepare(); err != nil {
		t.Fatalf("prepare: %v", err)
	}
	defer job.finish()
	if err := job.enterWritingState(); err != nil {
		t.Fatalf("enterWritingState: %v", err)
	}

	signal := make(chan struct{}, 1)
	job.onRewriteEntry = func(entry *core.Entry) {
		if entry.Meta.Ds == DataStructureSet && bytes.Equal(entry.Key, targetKey) {
			select {
			case signal <- struct{}{}:
			default:
			}
		}
	}

	rewriteDone := make(chan error, 1)
	go func() { rewriteDone <- job.rewrite() }()

	select {
	case <-signal:
	case err := <-rewriteDone:
		t.Fatalf("rewrite ended early: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for rewrite")
	}

	// concurrently remove m2 while merge is rewriting
	if err := db.Update(func(tx *Tx) error {
		return tx.SRem(bucket, targetKey, []byte("m2"))
	}); err != nil {
		t.Fatalf("srem: %v", err)
	}

	if err := <-rewriteDone; err != nil {
		t.Fatalf("rewrite: %v", err)
	}
	if err := job.commit(); err != nil {
		t.Fatalf("commit: %v", err)
	}
	if err := job.finalizeOutputs(); err != nil {
		t.Fatalf("finalize: %v", err)
	}
	if err := job.cleanupOldFiles(); err != nil {
		t.Fatalf("cleanup: %v", err)
	}
	if err := removeMergeManifest(dir); err != nil {
		t.Fatalf("manifest: %v", err)
	}

	// online state: m2 must be gone
	var online []byte
	_ = db.View(func(tx *Tx) error {
		ok, err := tx.SIsMember(bucket, targetKey, []byte("m2"))
		if err != nil {
			return err
		}
		if ok {
			online = []byte("m2 still present online")
		}
		return nil
	})
	if online != nil {
		t.Errorf("%s", online)
	}

	if err := db.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	db = nil

	db, err = Open(opts)
	if err != nil {
		t.Fatalf("reopen FAILED: %v", err)
	}

	for _, m := range members {
		var ok bool
		if err := db.View(func(tx *Tx) error {
			member, err := tx.SIsMember(bucket, targetKey, m)
			if err != nil {
				return err
			}
			ok = member
			return nil
		}); err != nil {
			t.Fatalf("sismember %s: %v", m, err)
		}
		want := !bytes.Equal(m, []byte("m2"))
		if ok != want {
			t.Errorf("member %q after reopen: got member=%v want %v", m, ok, want)
		}
	}
}

// Repro 3: list interleaving with merge - order and membership after reopen
func TestMergeV2ListInterleaveMatchesOnlineState(t *testing.T) {
	dir := t.TempDir()
	opts := DefaultOptions
	opts.Dir = dir
	opts.SegmentSize = 8 * 1024
	opts.EnableMergeV2 = true
	opts.EnableHintFile = true
	opts.RWMode = FileIO

	db, err := Open(opts)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer func() {
		if db != nil {
			_ = db.Close()
		}
	}()

	bucket := "listb"
	if err := db.Update(func(tx *Tx) error {
		return tx.NewBucket(DataStructureList, bucket)
	}); err != nil {
		t.Fatalf("bucket: %v", err)
	}

	listKey := []byte("l1")
	for i := 0; i < 10; i++ {
		if err := db.Update(func(tx *Tx) error {
			return tx.RPush(bucket, listKey, []byte(fmt.Sprintf("v%02d", i)))
		}); err != nil {
			t.Fatalf("rpush: %v", err)
		}
	}

	filler := bytes.Repeat([]byte("g"), 600)
	for i := 0; i < 30; i++ {
		if err := db.Update(func(tx *Tx) error {
			return tx.RPush(bucket, []byte(fmt.Sprintf("fill-%02d", i)), append(append([]byte(nil), filler...), byte(i)))
		}); err != nil {
			t.Fatalf("fill: %v", err)
		}
	}

	job := &mergeV2Job{db: db}
	if err := job.prepare(); err != nil {
		t.Fatalf("prepare: %v", err)
	}
	defer job.finish()
	if err := job.enterWritingState(); err != nil {
		t.Fatalf("enterWritingState: %v", err)
	}

	signal := make(chan struct{}, 1)
	job.onRewriteEntry = func(entry *core.Entry) {
		if entry.Meta.Ds == DataStructureList {
			if uk, _ := decodeListKey(entry.Key); bytes.Equal(uk, listKey) {
				select {
				case signal <- struct{}{}:
				default:
				}
			}
		}
	}

	rewriteDone := make(chan error, 1)
	go func() { rewriteDone <- job.rewrite() }()

	select {
	case <-signal:
	case err := <-rewriteDone:
		t.Fatalf("rewrite ended early: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for rewrite")
	}

	// concurrent pushes during merge
	var wg sync.WaitGroup
	for i := 10; i < 14; i++ {
		wg.Add(1)
		i := i
		go func() {
			defer wg.Done()
			if err := db.Update(func(tx *Tx) error {
				return tx.RPush(bucket, listKey, []byte(fmt.Sprintf("v%02d", i)))
			}); err != nil {
				t.Errorf("concurrent rpush: %v", err)
			}
		}()
	}
	wg.Wait()

	if err := <-rewriteDone; err != nil {
		t.Fatalf("rewrite: %v", err)
	}
	if err := job.commit(); err != nil {
		t.Fatalf("commit: %v", err)
	}
	if err := job.finalizeOutputs(); err != nil {
		t.Fatalf("finalize: %v", err)
	}
	if err := job.cleanupOldFiles(); err != nil {
		t.Fatalf("cleanup: %v", err)
	}
	if err := removeMergeManifest(dir); err != nil {
		t.Fatalf("manifest: %v", err)
	}

	var onlineItems [][]byte
	if err := db.View(func(tx *Tx) error {
		items, err := tx.LRange(bucket, listKey, 0, -1)
		if err != nil {
			return err
		}
		onlineItems = items
		return nil
	}); err != nil {
		t.Fatalf("online lrange: %v", err)
	}
	t.Logf("online list size: %d", len(onlineItems))

	if err := db.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	db = nil

	db, err = Open(opts)
	if err != nil {
		t.Fatalf("reopen FAILED: %v", err)
	}

	var reopenItems [][]byte
	if err := db.View(func(tx *Tx) error {
		items, err := tx.LRange(bucket, listKey, 0, -1)
		if err != nil {
			return err
		}
		reopenItems = items
		return nil
	}); err != nil {
		t.Fatalf("reopen lrange: %v", err)
	}

	if len(reopenItems) != len(onlineItems) {
		t.Fatalf("list size after reopen %d != online %d", len(reopenItems), len(onlineItems))
	}
	for i := range onlineItems {
		if !bytes.Equal(reopenItems[i], onlineItems[i]) {
			t.Fatalf("list order mismatch at %d: reopen=%q online=%q", i, reopenItems[i], onlineItems[i])
		}
	}
}

// TestMergeV2ReopenAcrossCyclesAllDataStructures exercises repeated
// merge + reopen cycles with BTree, Set, List and SortedSet data, including
// multi-entry transactions. It asserts the database always reopens and that
// every record is preserved exactly once with correct counts and ordering.
func TestMergeV2ReopenAcrossCyclesAllDataStructures(t *testing.T) {
	dir := t.TempDir()
	opts := DefaultOptions
	opts.Dir = dir
	opts.SegmentSize = 4 * 1024
	opts.EnableMergeV2 = true
	opts.EnableHintFile = true
	opts.RWMode = FileIO
	opts.SyncEnable = false

	const cycles = 3
	const perCycle = 40

	open := func() *DB {
		db, err := Open(opts)
		if err != nil {
			t.Fatalf("open failed: %v", err)
		}
		return db
	}

	db := open()
	if err := db.Update(func(tx *Tx) error {
		if err := tx.NewBucket(DataStructureBTree, "kv"); err != nil {
			return err
		}
		if err := tx.NewBucket(DataStructureSet, "set"); err != nil {
			return err
		}
		if err := tx.NewBucket(DataStructureList, "list"); err != nil {
			return err
		}
		return tx.NewBucket(DataStructureSortedSet, "zset")
	}); err != nil {
		t.Fatalf("buckets: %v", err)
	}

	for c := 0; c < cycles; c++ {
		base := c * perCycle
		// Multi-entry BTree transaction.
		if err := db.Update(func(tx *Tx) error {
			for i := 0; i < perCycle; i++ {
				k := []byte(fmt.Sprintf("kv-%d", base+i))
				if err := tx.Put("kv", k, []byte(fmt.Sprintf("v%d", base+i)), Persistent); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			t.Fatalf("kv cycle %d: %v", c, err)
		}

		// Set members added within one transaction.
		if err := db.Update(func(tx *Tx) error {
			members := make([][]byte, perCycle)
			for i := 0; i < perCycle; i++ {
				members[i] = []byte(fmt.Sprintf("m-%d", base+i))
			}
			return tx.SAdd("set", []byte("grp"), members...)
		}); err != nil {
			t.Fatalf("set cycle %d: %v", c, err)
		}

		// List pushes.
		for i := 0; i < perCycle; i++ {
			if err := db.Update(func(tx *Tx) error {
				return tx.RPush("list", []byte("l"), []byte(fmt.Sprintf("e-%d", base+i)))
			}); err != nil {
				t.Fatalf("list cycle %d: %v", c, err)
			}
		}

		// Sorted set members.
		for i := 0; i < perCycle; i++ {
			if err := db.Update(func(tx *Tx) error {
				return tx.ZAdd("zset", []byte("z"), float64(base+i), []byte(fmt.Sprintf("z-%d", base+i)))
			}); err != nil {
				t.Fatalf("zset cycle %d: %v", c, err)
			}
		}

		if err := db.Merge(); err != nil {
			t.Fatalf("merge cycle %d: %v", c, err)
		}
		if err := db.Close(); err != nil {
			t.Fatalf("close cycle %d: %v", c, err)
		}
		db = open()

		total := perCycle * (c + 1)
		// BTree: every key present with correct value.
		for j := 0; j < total; j++ {
			want := []byte(fmt.Sprintf("v%d", j))
			var got []byte
			if err := db.View(func(tx *Tx) error {
				v, err := tx.Get("kv", []byte(fmt.Sprintf("kv-%d", j)))
				if err != nil {
					return err
				}
				got = v
				return nil
			}); err != nil || !bytes.Equal(got, want) {
				t.Fatalf("cycle %d kv-%d: got %q want %q err=%v", c, j, got, want, err)
			}
		}

		// Set: exact cardinality, each member present once.
		var setCard int
		if err := db.View(func(tx *Tx) error {
			n, err := tx.SCard("set", []byte("grp"))
			if err != nil {
				return err
			}
			setCard = n
			return nil
		}); err != nil || setCard != total {
			t.Fatalf("cycle %d set cardinality: got %d want %d err=%v", c, setCard, total, err)
		}

		// List: exact length and order.
		var items [][]byte
		if err := db.View(func(tx *Tx) error {
			v, err := tx.LRange("list", []byte("l"), 0, -1)
			if err != nil {
				return err
			}
			items = v
			return nil
		}); err != nil || len(items) != total {
			t.Fatalf("cycle %d list length: got %d want %d err=%v", c, len(items), total, err)
		}
		for j := 0; j < total; j++ {
			want := []byte(fmt.Sprintf("e-%d", j))
			if !bytes.Equal(items[j], want) {
				t.Fatalf("cycle %d list order at %d: got %q want %q", c, j, items[j], want)
			}
		}

		// Sorted set: exact cardinality.
		var zCard int
		if err := db.View(func(tx *Tx) error {
			n, err := tx.ZCard("zset", []byte("z"))
			if err != nil {
				return err
			}
			zCard = n
			return nil
		}); err != nil || zCard != total {
			t.Fatalf("cycle %d zset cardinality: got %d want %d err=%v", c, zCard, total, err)
		}
	}

	if err := db.Close(); err != nil {
		t.Fatalf("final close: %v", err)
	}
}
