package analysis

import "testing"

// BenchmarkVoiceActivity measures the one-pass detector on a four second
// dialogue. It is bandwidth-bound: each sample is copied into the ring and every
// frame costs one FFT, so the figure is the whole cost of segmenting a file once.
func BenchmarkVoiceActivity(b *testing.B) {
	const rate = 48000.0
	x := dialogueSignal(rate)
	b.SetBytes(int64(len(x)) * 8)
	for b.Loop() {
		vb, err := NewVoiceActivityBuilder(rate, VoiceActivityOptions{})
		if err != nil {
			b.Fatal(err)
		}
		if err := vb.Write(x); err != nil {
			b.Fatal(err)
		}
		if _, err := vb.Close(); err != nil {
			b.Fatal(err)
		}
	}
}
