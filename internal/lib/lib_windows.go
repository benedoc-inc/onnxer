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
	"syscall"
)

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

// Open loads a DLL using the Windows syscall API.
func Open(path string, flags LoadFlags) (Handle, error) {
	// syscall.LoadLibrary's UTF16 conversion and error formatting are
	// exactly what we want here; purego itself uses the same routine
	// internally (see purego/syscall_windows.go).
	h, err := syscall.LoadLibrary(path)
	if err != nil {
		return 0, fmt.Errorf("failed to load library %q: %w", path, err)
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
