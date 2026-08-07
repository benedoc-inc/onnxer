package cstrings

import (
	"errors"
	"strings"
	"unicode/utf16"
)

// ErrPathContainsNUL is returned for a path holding an interior NUL, which
// cannot survive the round trip through a NUL-terminated C string.
var ErrPathContainsNUL = errors.New("cstrings: path contains a NUL")

// The ONNX Runtime C API spells every path parameter as ORTCHAR_T, which is a
// plain char on Unix but wchar_t on Windows. Handing UTF-8 bytes to a Windows
// build is not merely untidy: the runtime reads the buffer as UTF-16, so an
// ASCII path arrives as CJK mojibake. A model path then fails with
// "File doesn't exist", and an output path such as the optimized-model
// destination silently writes nothing at all.
//
// Both encoders are built on every platform so the Windows form stays testable
// from any host. OrtPath, defined per platform, selects the right one.
//
// This applies only to ORTCHAR_T parameters. Ordinary arguments such as an
// environment log id, session config keys, or tensor names are char* on every
// platform and must not be routed through here.

// utf8Path returns p as NUL-terminated UTF-8, the ORTCHAR_T form on Unix.
func utf8Path(p string) ([]byte, error) {
	if strings.IndexByte(p, 0) >= 0 {
		return nil, ErrPathContainsNUL
	}
	return append([]byte(p), 0), nil
}

// utf16Path returns p as NUL-terminated UTF-16LE, the ORTCHAR_T form on
// Windows. Windows is little-endian on every architecture Go supports.
func utf16Path(p string) ([]byte, error) {
	if strings.IndexByte(p, 0) >= 0 {
		return nil, ErrPathContainsNUL
	}
	units := utf16.Encode([]rune(p))
	buf := make([]byte, 0, len(units)*2+2)
	for _, u := range units {
		buf = append(buf, byte(u), byte(u>>8))
	}
	return append(buf, 0, 0), nil
}
