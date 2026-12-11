package nutsdb

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// readRSS returns current resident set size in KiB from /proc/self/status.
func readRSS() int64 {
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "VmHWM:") || strings.HasPrefix(line, "VmRSS:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				var kb int64
				fmt.Sscanf(fields[1], "%d", &kb)
				return kb
			}
		}
	}
	return 0
}

// BenchmarkMergeV2TargetWorkload reproduces the acceptance workload:
// 300k keys with 150k overwrite writes, then a single Merge V2.
func BenchmarkMergeV2TargetWorkload(b *testing.B) {
	const (
		totalKeys  = 300000
		overwrites = 150000
	)

	for n := 0; n < b.N; n++ {
		dir := filepath.Join(os.TempDir(), fmt.Sprintf("nutsdb-mergev2-target-%d", n))
		_ = os.RemoveAll(dir)

		opts := DefaultOptions
		opts.Dir = dir
		// 8MB segments force the ~40MB workload across several data files so
		// that a merge actually has multiple pending files to compact.
		opts.SegmentSize = 8 * MB
		opts.EnableHintFile = true
		opts.EnableMergeV2 = true
		opts.SyncEnable = false

		db, err := Open(opts)
		if err != nil {
			b.Fatalf("open: %v", err)
		}

		bucket := "bench"
		if err := db.Update(func(tx *Tx) error {
			return tx.NewBucket(DataStructureBTree, bucket)
		}); err != nil {
			b.Fatalf("bucket: %v", err)
		}

		// Populate 300k distinct keys in batches.
		for start := 0; start < totalKeys; start += 1000 {
			if err := db.Update(func(tx *Tx) error {
				for i := start; i < start+1000 && i < totalKeys; i++ {
					key := []byte(fmt.Sprintf("key-%06d", i))
					val := []byte(fmt.Sprintf("val-%06d", i))
					if err := tx.Put(bucket, key, val, Persistent); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				b.Fatalf("populate: %v", err)
			}
		}

		// Overwrite 150k keys.
		for start := 0; start < overwrites; start += 1000 {
			if err := db.Update(func(tx *Tx) error {
				for i := start; i < start+1000 && i < overwrites; i++ {
					key := []byte(fmt.Sprintf("key-%06d", i))
					val := []byte(fmt.Sprintf("new-%06d", i))
					if err := tx.Put(bucket, key, val, Persistent); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				b.Fatalf("overwrite: %v", err)
			}
		}

		runtime.GC()
		var ms0 runtime.MemStats
		runtime.ReadMemStats(&ms0)
		b.Logf("BEFORE merge: HeapAlloc=%.1fMiB Sys=%.1fMiB RSS=%.1fMiB",
			float64(ms0.HeapAlloc)/1024/1024, float64(ms0.Sys)/1024/1024, float64(readRSS())/1024)

		b.ResetTimer()
		if err := db.Merge(); err != nil {
			b.Fatalf("merge: %v", err)
		}
		b.StopTimer()

		var ms1 runtime.MemStats
		runtime.ReadMemStats(&ms1)
		b.Logf("AFTER merge: HeapAlloc=%.1fMiB Sys=%.1fMiB RSS=%.1fMiB",
			float64(ms1.HeapAlloc)/1024/1024, float64(ms1.Sys)/1024/1024, float64(readRSS())/1024)
		b.ReportMetric(float64(ms1.Sys-ms0.Sys)/1024/1024, "deltaSysMiB")
		b.ReportMetric(float64(ms1.HeapInuse)/1024/1024, "heapInuseMiB")

		if err := db.Close(); err != nil {
			b.Fatalf("close: %v", err)
		}
		_ = os.RemoveAll(dir)
	}
}
