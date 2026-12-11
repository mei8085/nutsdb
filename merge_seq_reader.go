package nutsdb

import (
	"bufio"
	"errors"
	"hash/crc32"
	"io"
	"os"

	"github.com/nutsdb/nutsdb/internal/core"
)

// sequentialEntryReader streams entries from a data file in on-disk order using
// a single buffered reader. Unlike fileRecovery.readEntry it never issues a
// Seek+Read syscall pair per entry and it reuses scratch buffers, which keeps a
// large merge off the garbage collector and avoids tens of thousands of syscalls.
//
// The reader owns the underlying file descriptor and closes it on release.
type sequentialEntryReader struct {
	fd     *os.File
	reader *bufio.Reader
	size   int64
	off    int64

	// Reusable scratch space for the fixed-size header window. Only header
	// metadata is parsed from it; payload bytes are copied into fresh entry
	// storage, so the buffer can be reused for every entry.
	headerBuf []byte
}

func newSequentialEntryReader(path string, bufSize int) (*sequentialEntryReader, error) {
	fd, err := os.OpenFile(path, os.O_RDWR, os.ModePerm)
	if err != nil {
		return nil, err
	}
	bufSize = calBufferSize(bufSize)
	info, err := fd.Stat()
	if err != nil {
		_ = fd.Close()
		return nil, err
	}
	return &sequentialEntryReader{
		fd:        fd,
		reader:    bufio.NewReaderSize(fd, bufSize),
		size:      info.Size(),
		headerBuf: make([]byte, core.MaxEntryHeaderSize),
	}, nil
}

// offset returns the file offset of the next entry to be read.
func (sr *sequentialEntryReader) offset() int64 { return sr.off }

// eof reports whether the reader has consumed the whole file.
func (sr *sequentialEntryReader) eof() bool { return sr.off >= sr.size }

// next reads and parses the next entry. At a clean end of file it returns
// (nil, nil). Returned entries are freshly allocated and safe to retain.
func (sr *sequentialEntryReader) next() (*core.Entry, error) {
	if sr.off >= sr.size {
		return nil, nil
	}

	// Peek the header window without consuming it. Near end of file fewer than
	// a full window may remain; Peek then returns the available bytes with an
	// error, which is still enough to parse the final header.
	window := len(sr.headerBuf)
	if remaining := sr.size - sr.off; int64(window) > remaining {
		window = int(remaining)
	}
	peeked, err := sr.reader.Peek(window)
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	if len(peeked) == 0 {
		return nil, nil
	}

	entry := new(core.Entry)
	headerSize, err := entry.ParseMeta(peeked)
	if err != nil {
		return nil, err
	}
	if entry.IsZero() {
		// Zero padding at tail: consume to EOF so callers stop cleanly.
		skip := sr.size - sr.off
		if _, derr := sr.reader.Discard(int(skip)); derr != nil {
			return nil, derr
		}
		sr.off = sr.size
		return nil, nil
	}

	// Compute the header portion of the CRC now, while peeked still aliases the
	// buffered bytes, so we never have to copy the header just for verification.
	headerCRC := crc32.ChecksumIEEE(peeked[4:headerSize])
	payloadSize := entry.Meta.PayloadSize()

	// Consume exactly the header, then read the key+value payload that follows.
	if _, err := sr.reader.Discard(int(headerSize)); err != nil {
		return nil, err
	}
	payload := make([]byte, payloadSize)
	if payloadSize > 0 {
		if _, err := io.ReadFull(sr.reader, payload); err != nil {
			return nil, err
		}
	}

	if err := entry.ParsePayload(payload); err != nil {
		return nil, err
	}
	crc := crc32.Update(headerCRC, crc32.IEEETable, entry.Key)
	crc = crc32.Update(crc, crc32.IEEETable, entry.Value)
	if crc != entry.Meta.Crc {
		return nil, ErrCrc
	}

	sr.off += entry.Size()
	return entry, nil
}

func (sr *sequentialEntryReader) release() error {
	return sr.fd.Close()
}
