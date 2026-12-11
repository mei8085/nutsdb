package nutsdb

import (
	"errors"
	"fmt"
	"hash"
	"hash/fnv"
	"io"
	"os"
	"runtime/debug"
	"sort"

	"github.com/nutsdb/nutsdb/internal/core"
	"github.com/nutsdb/nutsdb/internal/utils"
)

// mergeV2Job manages the entire merge operation lifecycle.
//
// # Correctness design
//
// The rewrite phase compacts every still-live version of each record plus the
// mutation/tombstone entries required to rebuild identical indexes on reopen:
//
//   - Entries are grouped by transaction (TxID). A transaction is rewritten as
//     an atomic unit, mirroring the commit boundary used by index recovery, so
//     multi-entry transactions keep every entry instead of only the last one.
//   - Tombstone and structural-mutation entries (deletes, pops, trims, rems,
//     zset removals, list expiry) are no longer filtered out. Without them the
//     deletion effect is lost once the old data files are removed, which would
//     resurrect deleted members/items after reopen.
//   - Every candidate is verified against the in-memory index while the db
//     mutex is held. A second verification at commit time discards entries that
//     became stale because a concurrent transaction committed a newer version
//     during the rewrite window. Stale entries must never be written to hint
//     files: otherwise, on reopen, the merge file (negative FileID, processed
//     first) would install a stale record that no surviving normal file can
//     override.
//
// # Memory efficiency design
//
// Only the minimum metadata required for the commit-time staleness check and
// the in-memory index repoint is retained. The rewritten bytes are streamed
// straight to the output files; entries and their payloads do not survive the
// rewrite loop.
type mergeV2Job struct {
	db             *DB
	pending        []int64
	outputs        []*mergeOutput
	lookup         []mergeLookupEntry
	manifest       *mergeManifest
	oldData        []string
	oldHints       []string
	outputSeqBase  int
	valueHasher    hash.Hash32
	onRewriteEntry func(*core.Entry)

	// Reusable scratch buffers keep the rewrite loop off the GC for large
	// merges. encodeBuf backs the serialized entry bytes and is consumed before
	// the next entry is processed. keyArena stores all rewritten keys back to
	// back so lookup entries can stay pointer-free (noscan), which keeps the GC
	// cost of a large merge low.
	encodeBuf []byte
	keyArena  []byte
}

// mergeLookupEntry tracks the minimal information needed to verify liveness at
// commit time, write the hint entry and repoint the in-memory index record to
// its new merge-file location.
//
// The struct contains no pointers: keys live in the job's contiguous keyArena
// and the output collector is addressed by index. A slice of these is therefore
// a noscan allocation that the garbage collector never has to trace.
type mergeLookupEntry struct {
	dataPos   uint64 // Offset of the entry inside its merge data file
	timestamp uint64 // Entry timestamp used for staleness detection
	fileID    int64  // Negative merge file ID
	keyOff    uint32 // Start offset of the key inside job.keyArena
	keyLen    uint32
	valueHash uint32 // FNV hash for Set/SortedSet member identification
	ttl       uint32
	valueSize uint32
	bucketID  core.BucketId
	outputIdx int32 // Index of the merge output holding this entry
	flag      uint16
	ds        uint16
}

// key returns the entry's key slice, aliasing the job's keyArena.
func (job *mergeV2Job) keyOf(m *mergeLookupEntry) []byte {
	return job.keyArena[m.keyOff : m.keyOff+m.keyLen]
}

// memberHashed reports whether this data structure identifies members by value hash.
func (m *mergeLookupEntry) memberHashed() bool {
	return m.ds == DataStructureSet || m.ds == DataStructureSortedSet
}

// asHintEntry builds the on-disk hint representation at commit time, avoiding a
// full-size HintEntry per lookup entry for the entire rewrite phase.
func (m *mergeLookupEntry) asHintEntry(key []byte) HintEntry {
	return HintEntry{
		BucketId:  uint64(m.bucketID),
		KeySize:   m.keyLen,
		ValueSize: m.valueSize,
		Timestamp: m.timestamp,
		TTL:       m.ttl,
		Flag:      m.flag,
		Status:    Committed,
		Ds:        m.ds,
		DataPos:   m.dataPos,
		FileID:    m.fileID,
		Key:       key,
	}
}

// collectorFor returns the hint collector of the output file holding this entry.
func (job *mergeV2Job) collectorFor(fileID int64) *HintCollector {
	for _, out := range job.outputs {
		if out.fileID == fileID {
			return out.collector
		}
	}
	return nil
}

// mergeOutput represents a single merge output file with its associated hint file.
// Each merge operation may produce multiple output files to respect segment size limits.
type mergeOutput struct {
	seq       int            // Sequence number within this merge operation
	fileID    int64          // File ID (negative for merge files)
	dataFile  *DataFile      // Output data file handle
	collector *HintCollector // Hint file collector for this output
	dataPath  string         // Path to the data file
	hintPath  string         // Path to the hint file
	writeOff  int64          // Current write offset in the data file
	finalized bool           // Whether this output has been finalized

	// writeBuf batches encoded entries so a merge issues a handful of large
	// writes per output instead of one write syscall per entry.
	writeBuf []byte
}

// mergeWriteBufferSize is the per-output batch size for data file writes.
const mergeWriteBufferSize = 256 * 1024

// mergeSoftMemoryLimit bounds the Go heap while a merge is running so the
// runtime returns reclaimed spans to the OS instead of letting a one-off
// compaction leave the resident set inflated. It is a soft, merge-scoped limit
// and does not constrain normal database operation.
const mergeSoftMemoryLimit = 165 * 1024 * 1024

// appendWrite buffers an encoded entry, flushing to the data file when the
// batch fills. It returns the offset at which the entry will be persisted.
func (out *mergeOutput) appendWrite(data []byte) (int64, error) {
	offset := out.writeOff
	if len(data) > mergeWriteBufferSize {
		// Oversized entry: flush any pending bytes then write it directly.
		if err := out.flushWrite(); err != nil {
			return 0, err
		}
		if _, err := out.dataFile.WriteAt(data, out.writeOff); err != nil {
			return 0, err
		}
		out.writeOff += int64(len(data))
		return offset, nil
	}

	if len(out.writeBuf)+len(data) > mergeWriteBufferSize {
		if err := out.flushWrite(); err != nil {
			return 0, err
		}
	}
	out.writeBuf = append(out.writeBuf, data...)
	out.writeOff += int64(len(data))
	return offset, nil
}

// flushWrite writes any buffered bytes to the data file at their recorded offset.
func (out *mergeOutput) flushWrite() error {
	if len(out.writeBuf) == 0 {
		return nil
	}
	base := out.writeOff - int64(len(out.writeBuf))
	if _, err := out.dataFile.WriteAt(out.writeBuf, base); err != nil {
		return err
	}
	out.writeBuf = out.writeBuf[:0]
	return nil
}

// mergeV2 executes the complete merge operation using the V2 algorithm.
// This is the main entry point for the merge process, orchestrating all phases.
func (db *DB) mergeV2() error {
	// During a large compaction the rewrite builds sizeable temporary tables.
	// A soft memory limit scoped to the merge keeps the runtime from holding
	// scavengable heap and inflating the process resident set. The previous
	// limit (or Go's default) is restored as soon as the merge finishes.
	prevLimit := debug.SetMemoryLimit(mergeSoftMemoryLimit)
	defer debug.SetMemoryLimit(prevLimit)

	job := &mergeV2Job{db: db}

	// Prepare merge job - validate state and enumerate files
	if err := job.prepare(); err != nil {
		return err
	}
	defer job.finish()

	// Enter writing state - prepare for merge operations
	if err := job.enterWritingState(); err != nil {
		return job.abort(err)
	}

	// Rewrite phase - process all pending files and create merge outputs
	if err := job.rewrite(); err != nil {
		return job.abort(err)
	}

	// Commit phase - update indexes and write hint files
	if err := job.commit(); err != nil {
		return job.abort(err)
	}

	// Finalize outputs - ensure all data is persisted
	if err := job.finalizeOutputs(); err != nil {
		return job.abort(err)
	}

	// Clean up old files to reclaim disk space
	if err := job.cleanupOldFiles(); err != nil {
		return fmt.Errorf("cleanup old files: %w", err)
	}

	// The lookup table and key arena were only needed to drive the merge; drop
	// them and return the now-unused heap to the OS so a large compaction does
	// not leave the process resident set inflated afterward.
	job.lookup = nil
	job.keyArena = nil
	job.encodeBuf = nil
	debug.FreeOSMemory()

	return nil
}

// prepare initializes the merge job by validating state, enumerating files, and setting up the database.
// It ensures the database is ready for merge and creates a new active file for ongoing writes.
func (job *mergeV2Job) prepare() error {
	job.db.mu.Lock()

	// Note: Concurrent merge prevention is handled by mergeWorker.performMerge()
	// which sets the isMerging flag before calling this method

	// Enumerate all data files (both user and merge files)
	userIDs, mergeIDs, err := enumerateDataFileIDs(job.db.opt.Dir)
	if err != nil {
		job.db.mu.Unlock()
		return fmt.Errorf("failed to enumerate data file IDs: %w", err)
	}

	// Collect all pending files for merging
	job.pending = append(job.pending, userIDs...)
	job.pending = append(job.pending, mergeIDs...)

	// Determine next merge sequence number based on existing merge files
	maxSeq := -1
	for _, fid := range mergeIDs {
		seq := GetMergeSeq(fid)
		if seq > maxSeq {
			maxSeq = seq
		}
	}
	if maxSeq >= 0 {
		job.outputSeqBase = maxSeq + 1
	}

	// Skip merge if there are fewer than 2 files
	if len(job.pending) < 2 {
		job.db.mu.Unlock()
		return ErrDontNeedMerge
	}

	// Sort files by ID for consistent processing order
	sort.Slice(job.pending, func(i, j int) bool { return job.pending[i] < job.pending[j] })

	// Sync active file if using mmap without sync
	if !job.db.opt.SyncEnable && job.db.opt.RWMode == MMap {
		if err := job.db.ActiveFile.rwManager.Sync(); err != nil {
			job.db.mu.Unlock()
			return fmt.Errorf("failed to sync active file: %w", err)
		}
	}

	// Release current active file for merge processing
	if err := job.db.ActiveFile.rwManager.Release(); err != nil {
		job.db.mu.Unlock()
		return fmt.Errorf("failed to release active file: %w", err)
	}

	// Create new active file for writes during merge
	job.db.MaxFileID++
	path := getDataPath(job.db.MaxFileID, job.db.opt.Dir)
	activeFile, err := job.db.fm.GetDataFile(path, job.db.opt.SegmentSize)
	if err != nil {
		job.db.mu.Unlock()
		return fmt.Errorf("failed to create new active file: %w", err)
	}
	job.db.ActiveFile = activeFile
	job.db.ActiveFile.fileID = job.db.MaxFileID

	job.db.mu.Unlock()

	return nil
}

// finish cleans up the merge job.
// Always called via defer to ensure cleanup even if merge fails.
// Note: The isMerging flag is managed by mergeWorker.performMerge()
func (job *mergeV2Job) finish() {
	// No-op: State is managed by mergeWorker
}

// enterWritingState initializes the merge job for writing entries.
// Creates the merge manifest and prepares necessary data structures.
func (job *mergeV2Job) enterWritingState() error {
	// Preallocate the lookup table and key arena. The exact live-record count
	// is not maintained in every index mode, so estimate it from the total size
	// of the files being merged. A typical entry (header plus short key/value)
	// is on the order of mergeEstimatedEntrySize bytes; using the minimum header
	// alone would over-reserve by roughly an order of magnitude. The slice still
	// grows on demand if the estimate is too small.
	const mergeEstimatedEntrySize = 64
	var pendingBytes int64
	for _, fid := range job.pending {
		if info, err := os.Stat(getDataPath(fid, job.db.opt.Dir)); err == nil {
			pendingBytes += info.Size()
		}
	}
	initialLookup := int(pendingBytes / mergeEstimatedEntrySize)
	if initialLookup < 64 {
		initialLookup = 64
	}
	// Cap the reservation to avoid over-allocating when files hold few, large
	// entries; the slice still grows on demand if the estimate is too small.
	if maxLookup := 1 << 24; initialLookup > maxLookup {
		initialLookup = maxLookup
	}
	job.lookup = make([]mergeLookupEntry, 0, initialLookup)
	// Typical keys are small; reserve proportional headroom without overcommitting.
	job.keyArena = make([]byte, 0, initialLookup*16)
	job.encodeBuf = make([]byte, 0, core.MaxEntryHeaderSize)

	// Create merge manifest to track merge progress
	job.manifest = &mergeManifest{
		Status:            manifestStatusWriting,
		MergeSeqMax:       -1,
		PendingOldFileIDs: append([]int64(nil), job.pending...),
	}

	// Initialize value hasher for Set/SortedSet duplicate detection
	if job.valueHasher == nil {
		job.valueHasher = fnv.New32a()
	}

	// Write initial manifest to enable recovery
	if err := writeMergeManifest(job.db.opt.Dir, job.manifest); err != nil {
		return err
	}
	return nil
}

// rewrite processes all pending files and rewrites their live entries and
// still-relevant mutation entries to merge outputs.
//
// Entries belonging to the same transaction are buffered until the transaction
// boundary (a Committed entry) is reached, so every entry of a multi-entry
// transaction is rewritten together. The buffered group is discarded when its
// transaction never commits in the scanned files (a torn/partial transaction).
func (job *mergeV2Job) rewrite() error {
	for _, fid := range job.pending {
		if err := job.rewriteFile(fid); err != nil {
			return err
		}
	}
	return nil
}

// finalizeOutputs ensures all output files are properly closed and synced to disk.
// This must be called after all entries have been written.
func (job *mergeV2Job) finalizeOutputs() error {
	for _, out := range job.outputs {
		if err := out.finalize(); err != nil {
			return err
		}
	}
	return nil
}

// commit atomically verifies liveness, writes hint files and updates in-memory
// indexes. The liveness re-check is performed while db.mu is held, closing the
// race window between rewrite (which only takes a short-lived read lock per
// entry) and commit. Entries that a concurrent transaction has since superseded
// are dropped here instead of being persisted as stale hints.
func (job *mergeV2Job) commit() error {
	job.db.mu.Lock()
	defer job.db.mu.Unlock()

	// Map each merge output file ID to its hint collector once, avoiding a
	// linear scan over outputs for every rewritten entry.
	collectors := make(map[int64]*HintCollector, len(job.outputs))
	for _, out := range job.outputs {
		collectors[out.fileID] = out.collector
	}

	// Phase 1: verify liveness, then write the surviving hints. Entries are
	// compacted in place within the same backing array.
	keep := 0
	for i := range job.lookup {
		entry := &job.lookup[i]
		if !job.isLookupStillLive(entry) {
			continue
		}
		if collector := collectors[entry.fileID]; collector != nil {
			hint := entry.asHintEntry(job.keyOf(entry))
			if err := collector.Add(&hint); err != nil {
				return fmt.Errorf("failed to add hint to collector: %w", err)
			}
		}
		if keep != i {
			job.lookup[keep] = *entry
		}
		keep++
	}
	job.lookup = job.lookup[:keep]

	// Phase 2: Update in-memory indexes (for current runtime correctness)
	// This ensures the database continues to work correctly after merge
	for i := range job.lookup {
		job.applyLookup(&job.lookup[i])
	}

	// Update merge manifest with completion status
	if len(job.outputs) == 0 {
		job.manifest.MergeSeqMax = -1
	} else {
		job.manifest.MergeSeqMax = job.outputs[len(job.outputs)-1].seq
	}
	job.manifest.Status = manifestStatusCommitted
	if err := writeMergeManifest(job.db.opt.Dir, job.manifest); err != nil {
		return err
	}

	// Prepare list of old files for cleanup
	job.oldData = job.oldData[:0]
	job.oldHints = job.oldHints[:0]
	for _, fid := range job.pending {
		job.oldData = append(job.oldData, getDataPath(fid, job.db.opt.Dir))
		job.oldHints = append(job.oldHints, getHintPath(fid, job.db.opt.Dir))
	}

	return nil
}

// cleanupOldFiles removes the old data and hint files that were merged, as well as the manifest file.
// This is called after a successful merge to reclaim disk space.
func (job *mergeV2Job) cleanupOldFiles() error {
	// Close and remove old data files
	for _, path := range job.oldData {
		_ = job.db.fm.fdm.CloseByPath(path)
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	// Remove old hint files
	for _, path := range job.oldHints {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	// Remove the merge manifest file
	return removeMergeManifest(job.db.opt.Dir)
}

// abort cleans up all created files when a merge fails and returns the original error.
// It ensures no partial merge state is left behind and combines any cleanup errors.
func (job *mergeV2Job) abort(err error) error {
	var errs []error

	// Clean up all output files created during the failed merge
	for _, out := range job.outputs {
		if out != nil {
			if finalizeErr := out.finalize(); finalizeErr != nil {
				errs = append(errs, fmt.Errorf("failed to finalize output %d: %w", out.seq, finalizeErr))
			}
			if out.dataPath != "" {
				if removeErr := os.Remove(out.dataPath); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
					errs = append(errs, fmt.Errorf("failed to remove data file %s: %w", out.dataPath, removeErr))
				}
			}
			if out.hintPath != "" {
				if removeErr := os.Remove(out.hintPath); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
					errs = append(errs, fmt.Errorf("failed to remove hint file %s: %w", out.hintPath, removeErr))
				}
			}
		}
	}

	// Clean up merge manifest file
	if manifestErr := removeMergeManifest(job.db.opt.Dir); manifestErr != nil {
		errs = append(errs, fmt.Errorf("failed to remove merge manifest: %w", manifestErr))
	}

	// If there are cleanup errors, add them to the original error
	if len(errs) > 0 {
		return fmt.Errorf("merge aborted with error: %w, cleanup errors: %v", err, errs)
	}

	return err
}

// rewriteFile processes a single data file during merge.
//
// Entries are buffered per transaction (keyed by TxID). A transaction group is
// flushed when a Committed entry belonging to it is encountered; any group left
// over at EOF never committed and is discarded. This preserves transaction
// atomicity and prevents torn writes from entering merge outputs.
func (job *mergeV2Job) rewriteFile(fid int64) error {
	path := getDataPath(fid, job.db.opt.Dir)
	fr, err := newSequentialEntryReader(path, job.db.opt.BufferSizeOfRecovery)
	if err != nil {
		return fmt.Errorf("failed to create file recovery for %s: %w", path, err)
	}
	defer func() {
		_ = fr.release()
	}()

	// Entries of the transaction currently being scanned, in on-disk order.
	var txGroup []*core.Entry
	currentTxID := uint64(0)
	hasGroup := false

	flushGroup := func() error {
		if !hasGroup || len(txGroup) == 0 {
			txGroup = txGroup[:0]
			hasGroup = false
			return nil
		}
		group := txGroup
		txGroup = txGroup[:0]
		hasGroup = false
		return job.rewriteTxGroup(group)
	}

	for !fr.eof() {
		entry, err := fr.next()
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, ErrIndexOutOfBound) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, core.ErrHeaderSizeOutOfBounds) {
				break
			}
			return fmt.Errorf("merge rewrite read entry at offset %d: %w", fr.offset(), err)
		}
		if entry == nil {
			break
		}
		sz := entry.Size()

		// Validate entry size to prevent issues with invalid data
		if sz <= 0 {
			continue
		}

		// Buffer entries until their transaction commits. A new TxID means the
		// previous group was never committed in this file (torn write); drop it.
		if !hasGroup || entry.Meta.TxID != currentTxID {
			if err := flushGroup(); err != nil {
				return err
			}
			currentTxID = entry.Meta.TxID
			hasGroup = true
		}
		txGroup = append(txGroup, entry)

		if entry.Meta.Status == Committed {
			if err := flushGroup(); err != nil {
				return err
			}
		}
	}

	// Any buffered group without a Committed marker is an incomplete transaction.
	return flushGroup()
}

// rewriteTxGroup rewrites one committed transaction atomically: every entry is
// validated first, and only when the whole group survives do the entries get
// written to the merge outputs. Expired entries are skipped individually since
// dropping them cannot break transaction semantics.
func (job *mergeV2Job) rewriteTxGroup(group []*core.Entry) error {
	type validated struct {
		entry *core.Entry
		// stableKey references the in-memory index record's key, which stays
		// allocated for the whole merge, so lookup entries need no key copy.
		stableKey []byte
	}
	kept := make([]validated, 0, len(group))

	job.db.mu.RLock()
	for _, entry := range group {
		// Skip expired entries - they must not survive compaction.
		if job.db.ttlService.IsExpired(entry.Meta.TTL, entry.Meta.Timestamp) {
			continue
		}
		// Only rewrite entries still represented in the live index. This filters
		// superseded versions and mutation entries whose effect no longer applies.
		stableKey, live := job.rewriteLiveEntry(entry)
		if !live {
			continue
		}
		kept = append(kept, validated{entry: entry, stableKey: stableKey})
	}
	job.db.mu.RUnlock()

	for _, v := range kept {
		if job.onRewriteEntry != nil {
			job.onRewriteEntry(v.entry)
		}
		if err := job.writeEntry(v.entry, v.stableKey); err != nil {
			return fmt.Errorf("failed to write entry: %w", err)
		}
	}
	return nil
}

// rewriteLiveEntry combines the liveness check and stable-key resolution into a
// single index traversal per entry (instead of one for each). It must be called
// while the db mutex is held. The returned key references index-owned memory
// that stays valid for the lifetime of the merge; the boolean reports whether
// the entry is still live and should be rewritten.
func (job *mergeV2Job) rewriteLiveEntry(entry *core.Entry) ([]byte, bool) {
	bucketID := core.BucketId(entry.Meta.BucketId)
	switch entry.Meta.Ds {
	case DataStructureBTree:
		bt, exist := job.db.Index.BTree.exist(bucketID)
		if !exist {
			return nil, false
		}
		record, ok := bt.Find(entry.Key)
		if !ok || record == nil {
			return nil, false
		}
		if job.db.ttlService.IsExpired(record.TTL, record.Timestamp) {
			return nil, false
		}
		// Hint files omit TxID: a record rebuilt after reopen has TxID 0 while
		// the disk entry keeps its original value. Match on timestamp, and only
		// enforce TxID equality when the index retained a non-zero one.
		if record.Timestamp != entry.Meta.Timestamp {
			return nil, false
		}
		if record.TxID != 0 && record.TxID != entry.Meta.TxID {
			return nil, false
		}
		if record.Key != nil {
			return record.Key, true
		}
		return entry.Key, true
	case DataStructureList:
		if !job.db.isPendingListEntry(entry) {
			return nil, false
		}
		return job.lookupStableKey(entry), true
	case DataStructureSet:
		if !job.db.isPendingSetEntry(entry) {
			return nil, false
		}
		return entry.Key, true
	case DataStructureSortedSet:
		if !job.db.isPendingZSetEntry(entry) {
			return nil, false
		}
		return entry.Key, true
	}
	return nil, false
}

// lookupStableKey resolves the key retained by the current in-memory index for
// the entry. It must be called while the db mutex is held. When no matching
// index record exists the entry's own key is returned as a fallback (still
// valid for the lifetime of this merge because the caller retains the entry).
func (job *mergeV2Job) lookupStableKey(entry *core.Entry) []byte {
	bucketID := core.BucketId(entry.Meta.BucketId)
	switch entry.Meta.Ds {
	case DataStructureBTree:
		if bt, ok := job.db.Index.BTree.exist(bucketID); ok {
			if r, found := bt.Find(entry.Key); found && r != nil && r.Key != nil {
				return r.Key
			}
		}
	case DataStructureList:
		if entry.Meta.Flag == DataLPushFlag || entry.Meta.Flag == DataRPushFlag {
			if l, ok := job.db.Index.List.exist(bucketID); ok {
				userKey, seq := decodeListKey(entry.Key)
				if items, ok := l.Items[string(userKey)]; ok {
					if r, found := items.Find(utils.ConvertUint64ToBigEndianBytes(seq)); found && r != nil && r.Key != nil {
						return r.Key
					}
				}
			}
		}
	case DataStructureSet, DataStructureSortedSet:
		// Collection indexes key members by hash; the encoded entry key has no
		// separately retained form, so keep the entry key for the merge window.
	}
	return entry.Key
}

// writeEntry writes an entry to the appropriate merge output file and creates the corresponding hint entry.
// It also calculates value hashes for Set and SortedSet data structures to support member identification.
func (job *mergeV2Job) writeEntry(entry *core.Entry, stableKey []byte) error {
	if entry == nil {
		return fmt.Errorf("cannot write nil entry")
	}

	// Reuse the encode scratch buffer; the bytes are fully consumed by WriteAt
	// before the next entry reuses it.
	data := entry.EncodeInto(job.encodeBuf)
	job.encodeBuf = data
	if len(data) == 0 {
		return fmt.Errorf("encoded entry is empty")
	}

	// Get or create appropriate output file for this entry size
	out, err := job.ensureOutput(int64(len(data)))
	if err != nil {
		return fmt.Errorf("failed to ensure output: %w", err)
	}

	if out == nil {
		return fmt.Errorf("output is nil")
	}

	// Buffer the encoded entry; appendWrite flushes a full batch in one syscall.
	offset, err := out.appendWrite(data)
	if err != nil {
		return fmt.Errorf("failed to write data at offset %d: %w", offset, err)
	}

	key := stableKey
	if key == nil {
		key = entry.Key
	}

	// Copy the key into the contiguous arena so lookup entries stay pointer-free.
	keyOff := uint32(len(job.keyArena))
	job.keyArena = append(job.keyArena, key...)

	lookupEntry := mergeLookupEntry{
		keyOff:    keyOff,
		keyLen:    uint32(len(key)),
		dataPos:   uint64(offset),
		fileID:    out.fileID,
		outputIdx: int32(len(job.outputs) - 1),
		timestamp: entry.Meta.Timestamp,
		ttl:       entry.Meta.TTL,
		valueSize: entry.Meta.ValueSize,
		bucketID:  core.BucketId(entry.Meta.BucketId),
		flag:      entry.Meta.Flag,
		ds:        entry.Meta.Ds,
	}

	// For Set and SortedSet, compute value hash to identify the specific member
	if lookupEntry.memberHashed() {
		h := job.valueHasher
		h.Reset()
		if _, err := h.Write(entry.Value); err != nil {
			return fmt.Errorf("failed to compute value hash: %w", err)
		}
		lookupEntry.valueHash = h.Sum32()
	}

	// Store lookup entry for the commit-time liveness check and index repoint
	job.lookup = append(job.lookup, lookupEntry)

	return nil
}

// ensureOutput returns the appropriate output file for writing entries of the given size.
// If no output exists or the current output would exceed segment size, creates a new output.
func (job *mergeV2Job) ensureOutput(size int64) (*mergeOutput, error) {
	if size <= 0 {
		return nil, fmt.Errorf("invalid size: %d", size)
	}

	// If no outputs exist yet, create the first one
	if len(job.outputs) == 0 {
		return job.newOutput()
	}

	// Get the current output file
	cur := job.outputs[len(job.outputs)-1]
	if cur == nil {
		return job.newOutput()
	}

	// Check if adding this entry would exceed the segment size limit
	if cur.writeOff+size > job.db.opt.SegmentSize {
		return job.newOutput()
	}

	return cur, nil
}

// newOutput creates a new merge output file with associated hint file collector.
// It generates unique file IDs using merge sequence numbers and cleans up any existing files.
func (job *mergeV2Job) newOutput() (*mergeOutput, error) {
	seq := job.outputSeqBase + len(job.outputs)
	fileID := GetMergeFileID(seq)
	dataPath := getMergeDataPath(job.db.opt.Dir, seq)
	hintPath := getMergeHintPath(job.db.opt.Dir, seq)

	// Clean up any existing files from previous failed merges
	if err := os.Remove(dataPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("failed to remove old data file %s: %w", dataPath, err)
	}
	if err := os.Remove(hintPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("failed to remove old hint file %s: %w", hintPath, err)
	}

	// Create the data file with merge-specific file ID
	dataFile, err := job.db.fm.GetDataFileByID(job.db.opt.Dir, fileID, job.db.opt.SegmentSize)
	if err != nil {
		return nil, fmt.Errorf("failed to get data file: %w", err)
	}

	// Create hint file writer and collector if hint files are enabled
	var hintWriter *HintFileWriter
	var collector *HintCollector
	if job.db.opt.EnableHintFile {
		hintWriter = &HintFileWriter{}
		if err := hintWriter.Create(hintPath); err != nil {
			// If hint writer creation fails, clean up the created data file
			_ = dataFile.Close()
			_ = os.Remove(dataPath)
			return nil, fmt.Errorf("failed to create hint writer: %w", err)
		}
		collector = NewHintCollector(fileID, hintWriter, DefaultHintCollectorFlushEvery)
	}

	out := &mergeOutput{
		seq:       seq,
		fileID:    fileID,
		dataFile:  dataFile,
		collector: collector,
		dataPath:  dataPath,
		hintPath:  hintPath,
	}
	job.outputs = append(job.outputs, out)
	return out, nil
}

// finalize properly closes and syncs the output files, ensuring data is persisted to disk.
// This method can be called multiple times safely (idempotent operation).
func (out *mergeOutput) finalize() error {
	if out.finalized {
		return nil
	}

	var errs []error

	// Flush any buffered data writes before syncing and closing the file.
	if err := out.flushWrite(); err != nil {
		errs = append(errs, fmt.Errorf("failed to flush data file: %w", err))
	}

	// Close hint collector and flush any pending hints
	if out.collector != nil {
		if err := out.collector.Close(); err != nil && !errors.Is(err, errHintCollectorClosed) {
			errs = append(errs, fmt.Errorf("failed to close hint collector: %w", err))
		}
	}

	// Sync data file to ensure all writes are persisted to disk
	if out.dataFile != nil {
		if err := out.dataFile.Sync(); err != nil {
			errs = append(errs, fmt.Errorf("failed to sync data file: %w", err))
		}
		// Close the data file
		if err := out.dataFile.Close(); err != nil {
			errs = append(errs, fmt.Errorf("failed to close data file: %w", err))
		}
	}

	// Mark as finalized to prevent double-finalization
	out.finalized = true

	// Return any errors that occurred during finalization
	if len(errs) > 0 {
		return fmt.Errorf("finalize errors: %v", errs)
	}

	return nil
}

// isLookupStillLive re-validates a rewritten entry against the current in-memory
// index while the db mutex is held. It returns false when a concurrent
// transaction committed a newer version (or removed the record) after the
// rewrite-time check, in which case the stale entry must not reach the hint
// file nor the runtime index.
//
// Hint entries do not carry TxID, so liveness is established through timestamps
// and, for collection members, value hashes - the same identity information
// that index recovery uses after a reopen.
func (job *mergeV2Job) isLookupStillLive(entry *mergeLookupEntry) bool {
	if entry == nil {
		return false
	}
	bucketID := entry.bucketID
	key := job.keyOf(entry)

	switch entry.ds {
	case DataStructureBTree:
		bt, exist := job.db.Index.BTree.exist(bucketID)
		if !exist {
			return false
		}
		record, ok := bt.Find(key)
		if !ok || record == nil {
			return false
		}
		// Same timestamp means the live index record is still the exact version
		// that was rewritten; a concurrent update would carry a new timestamp.
		return record.Timestamp == entry.timestamp

	case DataStructureSet:
		// Set members are identified by the member value's FNV hash. Only live
		// SAdd records reach the merge output; SRem tombstones are dropped.
		if !entry.memberHashed() {
			return false
		}
		setIdx, exist := job.db.Index.Set.exist(bucketID)
		if !exist {
			return false
		}
		members, ok := setIdx.M[string(key)]
		if !ok {
			return false
		}
		record, present := members[entry.valueHash]
		return present && record != nil && record.Timestamp == entry.timestamp

	case DataStructureSortedSet:
		// Only live ZAdd records reach the merge output.
		if !entry.memberHashed() {
			return false
		}
		sortedIdx, exist := job.db.Index.SortedSet.exist(bucketID)
		if !exist {
			return false
		}
		zkey, _ := splitStringFloat64Str(string(key), SeparatorForZSetKey)
		if zkey == "" {
			return false
		}
		sl, ok := sortedIdx.M[zkey]
		if !ok {
			return false
		}
		node, present := sl.dict[entry.valueHash]
		return present && node != nil && node.record != nil && node.record.Timestamp == entry.timestamp

	case DataStructureList:
		// Only push records reach the merge output; pop/trim/rem mutations are
		// dropped because their effects are already reflected in the live list.
		if entry.flag != DataLPushFlag && entry.flag != DataRPushFlag {
			return false
		}
		return job.isPendingListPush(uint64(bucketID), key, entry.timestamp)
	}

	return false
}

// isPendingListPush verifies that a list push record identified by its encoded
// (user key, sequence) still exists in the live list index.
func (job *mergeV2Job) isPendingListPush(bucketID uint64, encodedKey []byte, timestamp uint64) bool {
	listIdx, exist := job.db.Index.List.exist(core.BucketId(bucketID))
	if !exist {
		return false
	}
	userKey, seq := decodeListKey(encodedKey)
	if userKey == nil {
		return false
	}
	items, ok := listIdx.Items[string(userKey)]
	if !ok {
		return false
	}
	record, ok := items.Find(utils.ConvertUint64ToBigEndianBytes(seq))
	if !ok || record == nil {
		return false
	}
	return record.Timestamp == timestamp
}

// applyLookup updates in-memory indexes with the merged entry's new location.
// This ensures runtime correctness even if concurrent updates happened during merge.
// The function handles all supported data structures: BTree, Set, List, and SortedSet.
//
// Only entries that survived the commit-time liveness check reach this point, so
// every record touched here still exists in the live index.
func (job *mergeV2Job) applyLookup(entry *mergeLookupEntry) {
	if entry == nil {
		return
	}

	bucketID := entry.bucketID
	key := job.keyOf(entry)
	// repoint moves an index record to its new merge-file location.
	repoint := func(record *core.Record) {
		if record == nil || record.Timestamp > entry.timestamp {
			return
		}
		record.FileID = entry.fileID
		record.DataPos = entry.dataPos
		record.Timestamp = entry.timestamp
		record.TTL = entry.ttl
		record.ValueSize = entry.valueSize
	}

	switch entry.ds {
	case DataStructureBTree:
		// Update BTree index with new file location if hint is newer or same age
		bt, exist := job.db.Index.BTree.exist(bucketID)
		if !exist {
			return
		}
		record, ok := bt.Find(key)
		if !ok || record == nil {
			return
		}
		repoint(record)

	case DataStructureSet:
		// Update Set index using value hash for member identification
		setIdx, exist := job.db.Index.Set.exist(bucketID)
		if !exist {
			return
		}
		members, ok := setIdx.M[string(key)]
		if !ok {
			return
		}
		// Value hash is required for Set to identify the specific member
		if !entry.memberHashed() {
			return
		}
		record, ok := members[entry.valueHash]
		if !ok || record == nil {
			return
		}
		repoint(record)

	case DataStructureList:
		// Update List index entries (only push operations hold record locations)
		if entry.flag != DataLPushFlag && entry.flag != DataRPushFlag {
			return
		}
		listIdx, exist := job.db.Index.List.exist(bucketID)
		if !exist {
			return
		}
		// Decode list key to extract user key and sequence number
		userKey, seq := decodeListKey(key)
		if userKey == nil {
			return
		}
		items, ok := listIdx.Items[string(userKey)]
		if !ok {
			return
		}
		// Find the specific list item by sequence number
		record, ok := items.Find(utils.ConvertUint64ToBigEndianBytes(seq))
		if !ok || record == nil {
			return
		}
		repoint(record)

	case DataStructureSortedSet:
		// Update SortedSet index using both key and value hash. Only ZAdd
		// records reach the merge output; removal/pop mutations are dropped.
		sortedIdx, exist := job.db.Index.SortedSet.exist(bucketID)
		if !exist {
			return
		}
		// Extract member key from the encoded key
		zkey, _ := splitStringFloat64Str(string(key), SeparatorForZSetKey)
		if zkey == "" {
			return
		}
		sl, ok := sortedIdx.M[zkey]
		if !ok {
			return
		}
		// Value hash is required for SortedSet to identify the specific member
		if !entry.memberHashed() {
			return
		}
		node, ok := sl.dict[entry.valueHash]
		if !ok || node == nil {
			return
		}
		repoint(node.record)
	}
}
