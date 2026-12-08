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

package nutsdb

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"

	"github.com/nutsdb/nutsdb/internal/core"
	"github.com/nutsdb/nutsdb/internal/utils"
)

const (
	// recoveryReadBufferSize is the sequential read buffer used while scanning
	// data files during Open. Sequential buffered reads replace the previous
	// per-entry Seek+Read syscalls, which keeps opening a 300k-record file well
	// within the startup budget.
	recoveryReadBufferSize = 64 * KB
)

// ErrRecoveryCorrupt is returned when a record frame that is fully present on
// disk fails validation (bad CRC or malformed metadata). This is internal
// corruption: opening must fail instead of discarding the record as a tail.
var ErrRecoveryCorrupt = errors.New("recovery: corrupted data record")

// tailIncompleteError marks a record at the end of a data file whose bytes are
// not fully present because the process was interrupted while appending. The
// caller may discard the unfinished tail and truncate the file to the last
// durable commit boundary.
type tailIncompleteError struct {
	offset int64
	reason string
}

func (e *tailIncompleteError) Error() string {
	return fmt.Sprintf("recovery: incomplete tail record at offset %d: %s", e.offset, e.reason)
}

// isTailIncomplete reports whether err is an discardable unfinished-tail error.
func isTailIncomplete(err error) bool {
	var tailErr *tailIncompleteError
	return errors.As(err, &tailErr)
}

// dataFileScanner performs a strict, streaming and allocation-bounded scan of
// one data file.
//
// The on-disk entry format is identical for both RWMode values (FileIO and
// MMap); recovery therefore reads the file through ordinary buffered I/O and
// does not depend on the configured RWManager.
type dataFileScanner struct {
	path   string
	fd     *os.File
	reader *bufio.Reader
	size   int64
	// pos is the logical stream position (bytes handed out to callers). It is
	// always the real file offset of the next frame because frames are consumed
	// sequentially and their lengths are taken from the validated headers.
	pos    int64
	closed bool
}

// newDataFileScanner opens path for recovery scanning. The file is opened
// read-write so an unfinished tail can be truncated in place.
func newDataFileScanner(path string, bufSize int) (*dataFileScanner, error) {
	fd, err := os.OpenFile(path, os.O_RDWR, os.ModePerm)
	if err != nil {
		return nil, err
	}

	info, err := fd.Stat()
	if err != nil {
		_ = fd.Close()
		return nil, err
	}

	readBufSize := calBufferSize(bufSize)
	if readBufSize < recoveryReadBufferSize {
		readBufSize = recoveryReadBufferSize
	}

	return &dataFileScanner{
		path:   path,
		fd:     fd,
		reader: bufio.NewReaderSize(fd, readBufSize),
		size:   info.Size(),
	}, nil
}

// close releases the underlying file descriptor.
func (s *dataFileScanner) close() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.fd.Close()
}

// truncateTo discards every byte after off and persists the new length.
func (s *dataFileScanner) truncateTo(off int64) error {
	if off < 0 {
		off = 0
	}
	if err := s.fd.Truncate(off); err != nil {
		return err
	}
	return s.fd.Sync()
}

// Next returns the next fully validated entry together with its start offset.
//
// The return convention is:
//   - entry != nil, off, nil: a complete, CRC-valid record;
//   - nil, off, io.EOF: the log ends at a clean boundary (zero-filled
//     preallocation padding or exact EOF after a complete frame);
//   - nil, badOff, *tailIncompleteError: the next frame is unfinished and may
//     be discarded;
//   - nil, badOff, ErrRecoveryCorrupt (wrapping the cause): a complete frame
//     failed validation, i.e. internal corruption that must be rejected.
func (s *dataFileScanner) Next() (*core.Entry, int64, error) {
	off := s.pos

	// Read the header exactly: 4 CRC bytes followed by the nine varint
	// fields. Reading varints byte-by-byte (buffered) consumes exactly the
	// encoded header length, so payload bytes and the next frame are never
	// over-read.
	var headerBuf [core.MaxEntryHeaderSize]byte
	headerLen, err := s.readExactHeader(headerBuf[:])
	if err != nil {
		var tailErr *tailIncompleteError
		if errors.As(err, &tailErr) {
			tailErr.offset = off
			return nil, off, tailErr
		}
		return nil, off, err
	}
	headerBytes := headerBuf[:headerLen]

	meta, parsedHeaderSize, parseErr := parseRecoveryMeta(headerBytes)
	if parseErr != nil {
		return nil, off, fmt.Errorf("%w at offset %d: malformed header: %v", ErrRecoveryCorrupt, off, parseErr)
	}
	if parsedHeaderSize != headerLen {
		return nil, off, fmt.Errorf("%w at offset %d: header length mismatch", ErrRecoveryCorrupt, off)
	}

	// An all-zero header marks the end of meaningful data (sparse file
	// preallocation padding is observed as zero bytes).
	if meta.Crc == 0 && meta.KeySize == 0 && meta.ValueSize == 0 && meta.Timestamp == 0 {
		return nil, off, io.EOF
	}

	payloadSize := meta.PayloadSize()
	frameLen := headerLen + payloadSize

	// Frame completeness check against the real file size. This runs BEFORE
	// any payload allocation so a torn/garbage header declaring a huge length
	// cannot trigger a multi-gibibyte allocation (the abnormal-tail recovery
	// path stays bounded).
	if frameLen <= 0 || off+frameLen > s.size {
		return nil, off, &tailIncompleteError{
			offset: off,
			reason: fmt.Sprintf("frame length %d exceeds available bytes %d", frameLen, s.size-off),
		}
	}

	payload := make([]byte, payloadSize)
	if _, err := io.ReadFull(s.reader, payload); err != nil {
		return nil, off, &tailIncompleteError{
			offset: off,
			reason: "truncated payload: " + err.Error(),
		}
	}

	keySize := int(meta.KeySize)
	valueSize := int(meta.ValueSize)
	if int64(keySize)+int64(valueSize) != payloadSize {
		return nil, off, fmt.Errorf("%w at offset %d: payload size mismatch", ErrRecoveryCorrupt, off)
	}
	if keySize == 0 {
		return nil, off, fmt.Errorf("%w at offset %d: empty key", ErrRecoveryCorrupt, off)
	}

	entry := &core.Entry{Meta: meta}
	entry.Key = payload[:keySize]
	entry.Value = payload[keySize : keySize+valueSize]

	// Verify the CRC over the exact on-disk header prefix plus key and value.
	crc := crc32.ChecksumIEEE(headerBytes[4:])
	crc = crc32.Update(crc, crc32.IEEETable, entry.Key)
	crc = crc32.Update(crc, crc32.IEEETable, entry.Value)
	if crc != meta.Crc {
		return nil, off, fmt.Errorf("%w at offset %d: %w", ErrRecoveryCorrupt, off, ErrCrc)
	}

	s.pos = off + frameLen
	return entry, off, nil
}

// readExactHeader reads the 4-byte CRC and the nine Uvarint metadata fields,
// returning the exact encoded header length. A read hitting EOF before the
// header is complete is reported as a tailIncompleteError; a varint that
// exceeds the maximum Uvarint width is corruption.
func (s *dataFileScanner) readExactHeader(buf []byte) (int64, error) {
	if len(buf) < core.MaxEntryHeaderSize {
		return 0, fmt.Errorf("header buffer too small")
	}

	// CRC field (4 bytes). A zero-byte read at the boundary is a clean EOF;
	// a partial CRC is a torn tail.
	n, err := io.ReadFull(s.reader, buf[:4])
	if err != nil {
		if errors.Is(err, io.EOF) && n == 0 {
			return 0, io.EOF
		}
		return 0, &tailIncompleteError{reason: "truncated crc field: " + err.Error()}
	}
	headerLen := int64(4)

	// Nine varint fields; each terminates on a byte with the high bit clear.
	for field := 0; field < 9; field++ {
		varintBytes := 0
		for {
			b, readErr := s.reader.ReadByte()
			if readErr != nil {
				if errors.Is(readErr, io.EOF) {
					return 0, &tailIncompleteError{reason: fmt.Sprintf("truncated header varint field %d", field)}
				}
				return 0, readErr
			}
			if headerLen >= int64(len(buf)) {
				return 0, fmt.Errorf("%w: header exceeds maximum size", ErrRecoveryCorrupt)
			}
			buf[headerLen] = b
			headerLen++
			varintBytes++
			if b < 0x80 {
				break
			}
			// A Uvarint64 is at most 10 bytes; the 10th must carry at most
			// one payload bit.
			if varintBytes >= binary.MaxVarintLen64 {
				return 0, fmt.Errorf("%w: header varint field %d overflows", ErrRecoveryCorrupt, field)
			}
		}
	}
	return headerLen, nil
}

// parseRecoveryMeta decodes an entry header strictly. Unlike
// Entry.ParseMeta it rejects truncated or overflowing varints instead of
// silently advancing by a non-positive amount.
func parseRecoveryMeta(buf []byte) (*core.MetaData, int64, error) {
	if len(buf) < core.MinEntryHeaderSize {
		return nil, 0, core.ErrHeaderSizeOutOfBounds
	}

	meta := core.NewMetaData()
	meta.WithCrc(binary.LittleEndian.Uint32(buf[0:4]))

	index := 4
	readUvarint := func(field string) (uint64, error) {
		if index >= len(buf) {
			return 0, fmt.Errorf("field %s truncated", field)
		}
		value, n := binary.Uvarint(buf[index:])
		if n == 0 {
			return 0, fmt.Errorf("field %s varint truncated", field)
		}
		if n < 0 {
			return 0, fmt.Errorf("field %s varint overflow", field)
		}
		index += n
		return value, nil
	}

	timestamp, err := readUvarint("timestamp")
	if err != nil {
		return nil, 0, err
	}
	keySize, err := readUvarint("keySize")
	if err != nil {
		return nil, 0, err
	}
	valueSize, err := readUvarint("valueSize")
	if err != nil {
		return nil, 0, err
	}
	flag, err := readUvarint("flag")
	if err != nil {
		return nil, 0, err
	}
	ttl, err := readUvarint("ttl")
	if err != nil {
		return nil, 0, err
	}
	status, err := readUvarint("status")
	if err != nil {
		return nil, 0, err
	}
	ds, err := readUvarint("ds")
	if err != nil {
		return nil, 0, err
	}
	txID, err := readUvarint("txId")
	if err != nil {
		return nil, 0, err
	}
	bucketID, err := readUvarint("bucketId")
	if err != nil {
		return nil, 0, err
	}

	meta.
		WithTimeStamp(timestamp).
		WithKeySize(uint32(keySize)).
		WithValueSize(uint32(valueSize)).
		WithFlag(uint16(flag)).
		WithTTL(uint32(ttl)).
		WithStatus(uint16(status)).
		WithDs(uint16(ds)).
		WithTxID(txID).
		WithBucketId(bucketID)

	return meta, int64(index), nil
}

// logRecoveryTailDiscard records the tail truncation event.
func logRecoveryTailDiscard(path string, badOff, commitEnd int64, reason string) {
	utils.GetLogger().Printf(
		"recovery: discarding incomplete tail of %s at offset %d (%s); truncating to last committed offset %d",
		path, badOff, reason, commitEnd,
	)
}
