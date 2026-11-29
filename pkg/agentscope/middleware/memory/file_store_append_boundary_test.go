package memory

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// Successful appends must remain readable after loading either a valid
// unterminated final record or a torn final record from an interrupted write.
func TestFileStore_AppendPreservesLastRecordBoundary(t *testing.T) {
	const valid = `{"id":"mem_1","text":"before restart","user_id":"u1","agent_id":"a"}`
	const torn = `{"id":"mem_2","text":"interrupted`
	cases := []struct {
		name string
		raw  string
	}{
		{"valid_with_lf_control", valid + "\n"},
		{"valid_without_lf", valid},
		{"torn_tail_without_lf", valid + "\n" + torn},
		{"torn_tail_with_lf_control", valid + "\n" + torn + "\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, FileStoreFilename), []byte(tc.raw), 0o644); err != nil {
				t.Fatal(err)
			}
			ctx := context.Background()
			store, err := NewFileStore(dir)
			if err != nil {
				t.Fatal(err)
			}
			before, err := store.List(ctx, "u1")
			if err != nil {
				t.Fatal(err)
			}
			if len(before) != 1 || before[0].Text != "before restart" {
				t.Fatalf("accepted seed must load one intact record: %+v", before)
			}
			if err := store.Add(ctx, "after recovery", "u1", "a"); err != nil {
				t.Fatal(err)
			}
			want := []string{"before restart", "after recovery"}
			live, err := store.List(ctx, "u1")
			if err != nil {
				t.Fatal(err)
			}
			if got := fileStoreBoundaryTexts(live); !reflect.DeepEqual(got, want) {
				t.Fatalf("successful Add not visible immediately: got=%q want=%q", got, want)
			}
			reopened, err := NewFileStore(dir)
			if err != nil {
				t.Fatal(err)
			}
			persisted, err := reopened.List(ctx, "u1")
			if err != nil {
				t.Fatal(err)
			}
			if got := fileStoreBoundaryTexts(persisted); !reflect.DeepEqual(got, want) {
				t.Fatalf("successful Add lost after reopen: got=%q want=%q", got, want)
			}
		})
	}
}

func fileStoreBoundaryTexts(memories []Memory) []string {
	texts := make([]string, 0, len(memories))
	for _, memory := range memories {
		texts = append(texts, memory.Text)
	}
	return texts
}
