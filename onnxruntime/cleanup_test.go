package onnxruntime

import (
	"bytes"
	"os"
	"runtime"
	"testing"
)

// Every type that owns a native handle registers a GC cleanup as a safety net
// for callers who drop it without calling Close. runtime.AddCleanup forbids the
// cleanup function from closing over the object it is registered on: doing so
// keeps the object permanently reachable, so the cleanup can never run. Go 1.25
// and earlier accepted such a registration silently and simply leaked the native
// handle; Go 1.26 panics at the point of registration.
//
// These tests construct each cleanup-registering type and then drop it without
// Close, forcing the cleanup path to be exercised. Before the fix they panic on
// Go 1.26 with "cleanup function closes over ptr, cleanup will never run".
func TestCleanupRegistrationDoesNotCloseOverObject(t *testing.T) {
	rt := newTestRuntime(t)

	modelData, err := os.ReadFile(testModelPath())
	if err != nil {
		t.Fatalf("Failed to read model file: %v", err)
	}

	// Each subtest deliberately abandons the object instead of closing it.
	t.Run("Env", func(t *testing.T) {
		if _, err := rt.NewEnv("cleanup-env", LoggingLevelWarning); err != nil {
			t.Fatalf("NewEnv: %v", err)
		}
	})

	t.Run("EnvWithGlobalThreadPools", func(t *testing.T) {
		opts, err := rt.NewThreadingOptions()
		if err != nil {
			t.Fatalf("NewThreadingOptions: %v", err)
		}
		defer opts.Close()
		if _, err := rt.NewEnvWithGlobalThreadPools("cleanup-env-gtp", LoggingLevelWarning, opts); err != nil {
			t.Fatalf("NewEnvWithGlobalThreadPools: %v", err)
		}
	})

	t.Run("ThreadingOptions", func(t *testing.T) {
		if _, err := rt.NewThreadingOptions(); err != nil {
			t.Fatalf("NewThreadingOptions: %v", err)
		}
	})

	t.Run("PrepackedWeightsContainer", func(t *testing.T) {
		if _, err := rt.NewPrepackedWeightsContainer(); err != nil {
			t.Fatalf("NewPrepackedWeightsContainer: %v", err)
		}
	})

	t.Run("Value", func(t *testing.T) {
		v, err := NewTensorValue(rt, []float32{1, 2, 3, 4}, []int64{1, 4})
		if err != nil {
			t.Fatalf("NewTensorValue: %v", err)
		}
		// Also exercise the second cleanup registered by the shape-info path.
		if _, err := v.GetTensorElementCount(); err != nil {
			t.Fatalf("GetTensorElementCount: %v", err)
		}
	})

	t.Run("Session", func(t *testing.T) {
		env, err := rt.NewEnv("cleanup-session", LoggingLevelWarning)
		if err != nil {
			t.Fatalf("NewEnv: %v", err)
		}
		defer env.Close()
		if _, err := rt.NewSessionFromReader(env, bytes.NewReader(modelData), nil); err != nil {
			t.Fatalf("NewSessionFromReader: %v", err)
		}
	})

	t.Run("IoBinding", func(t *testing.T) {
		session := newTestSession(t, rt)
		if _, err := session.NewIoBinding(); err != nil {
			t.Fatalf("NewIoBinding: %v", err)
		}
	})

	// Give the abandoned objects a chance to be collected and their cleanups
	// to run, so a cleanup that misbehaves surfaces here rather than later.
	runtime.GC()
	runtime.GC()
}

// Close must remain safe and idempotent now that it also stops the registered
// cleanup, and the object must stay valid across the Stop call.
func TestCloseIsIdempotentAfterCleanupStop(t *testing.T) {
	rt := newTestRuntime(t)

	env, err := rt.NewEnv("cleanup-idempotent", LoggingLevelWarning)
	if err != nil {
		t.Fatalf("NewEnv: %v", err)
	}
	env.Close()
	env.Close()

	v, err := NewTensorValue(rt, []float32{1, 2, 3, 4}, []int64{1, 4})
	if err != nil {
		t.Fatalf("NewTensorValue: %v", err)
	}
	v.Close()
	v.Close()

	runtime.GC()
}
