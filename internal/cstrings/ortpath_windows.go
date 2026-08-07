//go:build windows

package cstrings

// OrtPath encodes a filesystem path as ONNX Runtime's ORTCHAR_T, which is
// wchar_t on Windows, so the result is NUL-terminated UTF-16LE. The caller must
// keep the returned slice alive for as long as ONNX Runtime may read from it,
// and pass &buf[0]. See the commentary in ortpath.go.
func OrtPath(p string) ([]byte, error) {
	return utf16Path(p)
}
