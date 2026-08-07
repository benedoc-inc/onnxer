// SPDX-License-Identifier: Apache-2.0

//go:build darwin || freebsd || linux || netbsd

package lib

import (
	"fmt"

	"github.com/ebitengine/purego"
)

// Common dlopen flags, reproduced here so callers do not need to import
// purego directly to pass flags to Open. The values match purego's
// RTLD_* constants on Unix.
const (
	RTLD_LAZY   = LoadFlags(purego.RTLD_LAZY)
	RTLD_NOW    = LoadFlags(purego.RTLD_NOW)
	RTLD_GLOBAL = LoadFlags(purego.RTLD_GLOBAL)
	RTLD_LOCAL  = LoadFlags(purego.RTLD_LOCAL)
)

// Open loads the shared library at the given path using dlopen.
func Open(path string, flags LoadFlags) (Handle, error) {
	h, err := purego.Dlopen(path, int(flags))
	if err != nil {
		return 0, fmt.Errorf("failed to load library %q: %w", path, err)
	}
	return Handle(h), nil
}

// Lookup returns the raw address of the named symbol in the loaded library.
func (h Handle) Lookup(name string) (uintptr, error) {
	addr, err := purego.Dlsym(uintptr(h), name)
	if err != nil {
		return 0, err
	}
	return addr, nil
}

// Close releases the library handle via dlclose.
func (h Handle) Close() error {
	return purego.Dlclose(uintptr(h))
}
