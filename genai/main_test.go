package genai

import (
	"os"
	"testing"
)

var (
	libraryPath   string
	testModelPath string
)

// isModelAvailable checks if a test model path is configured.
func isModelAvailable() bool {
	return testModelPath != ""
}

// runtimeUnavailable ends the test for a GenAI library that would not load.
//
// A missing library is a skip when nobody asked for one, so a plain `go test`
// on a machine without GenAI installed still passes. Once
// ONNXRUNTIME_GENAI_LIB_PATH points somewhere, failing to load it is a real
// failure: that is the case in CI, and treating it as a skip would let the
// platform quietly stop being covered, which is exactly how the Windows loader
// went unexercised for so long.
func runtimeUnavailable(t *testing.T, err error) {
	t.Helper()

	if libraryPath == "" {
		t.Skipf("Skipping: GenAI library not available: %v", err)
	}
	t.Fatalf("GenAI library at ONNXRUNTIME_GENAI_LIB_PATH=%q failed to load: %v", libraryPath, err)
}

// newTestRuntime creates a new Runtime for testing.
func newTestRuntime(t *testing.T) *Runtime {
	t.Helper()

	// Use environment variable if set, otherwise let the system search standard paths
	rt, err := NewRuntime(libraryPath)
	if err != nil {
		runtimeUnavailable(t, err)
	}
	t.Cleanup(func() { rt.Close() })

	return rt
}

// newTestModel creates a new Model for testing.
func newTestModel(t *testing.T, rt *Runtime) *Model {
	t.Helper()

	if !isModelAvailable() {
		t.Skip("Test model not available. Set ONNXRUNTIME_GENAI_MODEL_PATH environment variable.")
	}

	model, err := rt.NewModel(testModelPath, nil)
	if err != nil {
		t.Fatalf("Failed to create model: %v", err)
	}
	t.Cleanup(func() { model.Close() })

	return model
}

// newTestTokenizer creates a new Tokenizer for testing.
func newTestTokenizer(t *testing.T, model *Model) *Tokenizer {
	t.Helper()

	tokenizer, err := model.NewTokenizer()
	if err != nil {
		t.Fatalf("Failed to create tokenizer: %v", err)
	}
	t.Cleanup(func() { tokenizer.Close() })

	return tokenizer
}

func TestMain(m *testing.M) {
	libraryPath = os.Getenv("ONNXRUNTIME_GENAI_LIB_PATH")
	testModelPath = os.Getenv("ONNXRUNTIME_GENAI_MODEL_PATH")

	m.Run()
}
