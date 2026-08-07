package cstrings

import (
	"bytes"
	"errors"
	"testing"
)

func TestUTF8Path(t *testing.T) {
	got, err := utf8Path(`/tmp/model.onnx`)
	if err != nil {
		t.Fatalf("utf8Path: %v", err)
	}
	want := append([]byte(`/tmp/model.onnx`), 0)
	if !bytes.Equal(got, want) {
		t.Errorf("utf8Path = %q, want %q", got, want)
	}
}

// The Windows encoding is verified here rather than only on a Windows host,
// since a wrong encoding shows up as mojibake inside ONNX Runtime rather than
// as a Go-level error.
func TestUTF16Path(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want []byte
	}{
		{
			name: "ascii windows path",
			in:   `C:\m.onnx`,
			want: []byte{
				'C', 0, ':', 0, '\\', 0, 'm', 0, '.', 0,
				'o', 0, 'n', 0, 'n', 0, 'x', 0, 0, 0,
			},
		},
		{
			name: "empty",
			in:   "",
			want: []byte{0, 0},
		},
		{
			name: "non-ascii stays one unit",
			in:   "é",
			want: []byte{0xE9, 0x00, 0, 0},
		},
		{
			name: "astral plane becomes a surrogate pair",
			in:   "\U0001F600",
			want: []byte{0x3D, 0xD8, 0x00, 0xDE, 0, 0},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := utf16Path(tc.in)
			if err != nil {
				t.Fatalf("utf16Path(%q): %v", tc.in, err)
			}
			if !bytes.Equal(got, tc.want) {
				t.Errorf("utf16Path(%q) = % x, want % x", tc.in, got, tc.want)
			}
			if len(got)%2 != 0 {
				t.Errorf("utf16Path(%q) produced an odd length %d", tc.in, len(got))
			}
		})
	}
}

// A UTF-8 path handed to a Windows build is read as UTF-16, which is what
// turned an ASCII model path into CJK text and made ONNX Runtime report the
// file as missing. Guard the two encodings against silently converging.
func TestUTF16PathIsNotUTF8Path(t *testing.T) {
	const p = `D:\a\onnxer\model.onnx`

	u8, err := utf8Path(p)
	if err != nil {
		t.Fatalf("utf8Path: %v", err)
	}
	u16, err := utf16Path(p)
	if err != nil {
		t.Fatalf("utf16Path: %v", err)
	}
	if bytes.Equal(u8, u16) {
		t.Fatal("UTF-8 and UTF-16 encodings are identical")
	}
	if len(u16) != len(p)*2+2 {
		t.Errorf("utf16Path length = %d, want %d for an all-ASCII path", len(u16), len(p)*2+2)
	}
	// Reading the UTF-16 buffer as if it were UTF-8 is exactly the corruption
	// seen in the ONNX Runtime error message, so it must not round trip.
	if string(u16[:len(u16)-2]) == p {
		t.Error("UTF-16 buffer decodes as the original path when read as bytes")
	}
}

func TestOrtPathRejectsInteriorNUL(t *testing.T) {
	for _, fn := range []struct {
		name string
		f    func(string) ([]byte, error)
	}{
		{"utf8Path", utf8Path},
		{"utf16Path", utf16Path},
		{"OrtPath", OrtPath},
	} {
		t.Run(fn.name, func(t *testing.T) {
			if _, err := fn.f("a\x00b"); !errors.Is(err, ErrPathContainsNUL) {
				t.Errorf("%s: err = %v, want ErrPathContainsNUL", fn.name, err)
			}
		})
	}
}

// OrtPath must resolve to the encoding the local platform's ONNX Runtime
// expects, whichever file the build tags selected.
func TestOrtPathMatchesPlatformEncoding(t *testing.T) {
	const p = "model.onnx"

	got, err := OrtPath(p)
	if err != nil {
		t.Fatalf("OrtPath: %v", err)
	}
	u8, _ := utf8Path(p)
	u16, _ := utf16Path(p)

	switch {
	case bytes.Equal(got, u8), bytes.Equal(got, u16):
	default:
		t.Errorf("OrtPath returned % x, matching neither encoding", got)
	}
}
