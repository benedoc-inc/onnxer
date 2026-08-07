// Package lib provides a cross-platform helper for loading shared libraries
// and looking up symbols. It wraps purego on Unix platforms and the syscall
// package on Windows, exposing a uniform API so callers do not need to branch
// on GOOS themselves.
//
// On Unix (darwin, freebsd, linux, netbsd) this delegates to purego.Dlopen
// and purego.Dlsym. On Windows it uses syscall.LoadLibrary and
// syscall.GetProcAddress, since purego does not expose Dlopen/Dlsym there.
//
// Symbol registration (RegisterFunc / RegisterLibFunc) is delegated to
// purego, which already handles the platform differences for that path.
package lib

import "github.com/ebitengine/purego"

// LoadFlags are flags passed to the underlying loader. On Unix these map
// directly to dlopen flags (e.g. RTLD_NOW | RTLD_GLOBAL). On Windows flags
// are ignored.
type LoadFlags int

// Handle is an opaque reference to a loaded shared library. It is safe to
// pass by value. A zero Handle is not a valid handle.
type Handle uintptr

// RegisterLibFunc looks up name in the library and registers it as a Go
// function pointer, panicking if the symbol is not found. It is a thin
// wrapper around purego.RegisterLibFunc.
func (h Handle) RegisterLibFunc(fptr any, name string) {
	purego.RegisterLibFunc(fptr, uintptr(h), name)
}

// RegisterFunc registers a known symbol address as a Go function pointer.
// It is a thin wrapper around purego.RegisterFunc.
func (h Handle) RegisterFunc(fptr any, symbol uintptr) {
	purego.RegisterFunc(fptr, symbol)
}
