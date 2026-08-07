// SPDX-License-Identifier: Apache-2.0

//go:build windows

//
// Windows implementation of the lib package. purego does not expose
// Dlopen/Dlsym/Dlclose on Windows; it uses the syscall package internally.
// We replicate that here so that callers have a single, uniform API.
//
// Flag constants are defined so that code passing RTLD_NOW | RTLD_GLOBAL
// still compiles on Windows; the values are ignored by Open.

package lib

import (
	"fmt"
	"runtime"
	"syscall"
	"unsafe"
)

var (
	kernel32           = syscall.NewLazyDLL("kernel32.dll")
	procLoadLibraryExW = kernel32.NewProc("LoadLibraryExW")
)

// loadWithAlteredSearchPath makes Windows search the directory holding the
// library being loaded when resolving that library's own dependencies.
const loadWithAlteredSearchPath = 0x00000008

// Windows-compatible flag constants. The values are taken from the Unix
// dlopen constants so that callers using lib.RTLD_NOW | lib.RTLD_GLOBAL
// compile unchanged on Windows. The actual values are ignored by Open
// on Windows, but we keep them non-zero to avoid surprising behaviour
// if any caller branches on them.
const (
	RTLD_LAZY   = LoadFlags(0)
	RTLD_NOW    = LoadFlags(2)
	RTLD_GLOBAL = LoadFlags(0x100)
	RTLD_LOCAL  = LoadFlags(0)
)

// Open loads a DLL, resolving its dependencies from its own directory.
//
// syscall.LoadLibrary is not sufficient here. The Go runtime hardens the
// process with SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32), so a
// plain LoadLibrary will not look beside the DLL it just loaded when resolving
// that DLL's imports. A self-contained library such as onnxruntime.dll loads
// anyway, but one that imports a sibling does not: onnxruntime-genai.dll
// statically imports onnxruntime.dll, and fails with "a dynamic link library
// (DLL) initialization routine failed" even with both files in the same folder
// and on PATH.
//
// LOAD_WITH_ALTERED_SEARCH_PATH restores that lookup for an absolute path,
// which matches what dlopen already does with an absolute path on Unix. It has
// no effect on a bare library name, where the ordinary search order applies.
func Open(path string, flags LoadFlags) (Handle, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return 0, fmt.Errorf("invalid library path %q: %w", path, err)
	}

	h, _, callErr := procLoadLibraryExW.Call(
		uintptr(unsafe.Pointer(p)), 0, loadWithAlteredSearchPath)
	runtime.KeepAlive(p)
	if h == 0 {
		return 0, fmt.Errorf("failed to load library %q: %w", path, callErr)
	}
	return Handle(h), nil
}

// Lookup returns the raw address of the named symbol in the loaded DLL.
func (h Handle) Lookup(name string) (uintptr, error) {
	addr, err := syscall.GetProcAddress(syscall.Handle(h), name)
	if err != nil {
		return 0, fmt.Errorf("failed to find symbol %q: %w", name, err)
	}
	return addr, nil
}

// Close releases the DLL handle via FreeLibrary.
func (h Handle) Close() error {
	if err := syscall.FreeLibrary(syscall.Handle(h)); err != nil {
		return fmt.Errorf("failed to free library: %w", err)
	}
	return nil
}
