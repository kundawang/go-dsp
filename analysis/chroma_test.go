package analysis

import (
	"math"
	"slices"
	"testing"
)

// tone is a fixed sine at hz, long enough for nFrames of the given options.
func tone(rate, hz float64, n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = math.Cos(2 * math.Pi * hz * float64(i) / rate)
	}
	return x
}

// TestChromaPeakClass is the contract the whole feature is checked against: a
// tone and its octave up fold to the same pitch class, and a tone a fifth
// away lands in a different one. 440 and 880 Hz are both A; 523.25 Hz is C5.
func TestChromaPeakClass(t *testing.T) {
	const rate = 48000.0
	opt := ChromaOptions{Size: 8192, Norm: ChromaNormMax}

	classOf := func(hz float64) int {
		c, err := ChromaOf(tone(rate, hz, 4*8192), rate, opt)
		if err != nil {
			t.Fatal(err)
		}
		// Every frame of a steady tone must agree, not just the average.
		pc := c.PeakClass(0)
		for f := range c.Frames {
			if got := c.PeakClass(f); got != pc {
				t.Fatalf("%.2f Hz: frame %d peaks at class %d, frame 0 at %d", hz, f, got, pc)
			}
		}
		return pc
	}

	a4, a5 := classOf(440), classOf(880)
	if a4 != 9 || a5 != 9 {
		t.Errorf("440 Hz peaks at %s and 880 Hz at %s, both want A", ChromaNames[a4], ChromaNames[a5])
	}
	if c5 := classOf(523.25); c5 != 0 {
		t.Errorf("523.25 Hz peaks at %s, want C", ChromaNames[c5])
	}
	if classOf(523.25) == a4 {
		t.Error("C5 and A4 folded to the same class")
	}

	// With the peak normalization the strongest class reads exactly one.
	c, err := ChromaOf(tone(rate, 440, 4*8192), rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if got := c.Frames[0][9]; got != 1 {
		t.Errorf("the peak class reads %v under ChromaNormMax, want 1", got)
	}
}

// TestChromaOctaveFolding sums a tone across octaves: equal tones at 220,
// 440 and 880 Hz played together put their energy in one class, and the
// classes beside it stay near the window's leakage floor.
func TestChromaOctaveFolding(t *testing.T) {
	const rate = 48000.0
	x := tone(rate, 220, 4*8192)
	for i := range x {
		x[i] /= 3
	}
	add := func(hz float64) {
		for i := range x {
			x[i] += math.Cos(2*math.Pi*hz*float64(i)/rate) / 3
		}
	}
	add(440)
	add(880)

	c, err := ChromaOf(x, rate, ChromaOptions{Size: 8192, Norm: ChromaNormSum})
	if err != nil {
		t.Fatal(err)
	}
	row := c.Frames[0]
	if pc := c.PeakClass(0); pc != 9 {
		t.Fatalf("three octaves of A peak at %s, want A", ChromaNames[pc])
	}
	// Nearly everything is in the one class; what is not is the window's main
	// lobe reaching bins up to a semitone off the center, whose soft weights
	// hand a share to the neighboring classes by design.
	if row[9] < 0.7 {
		t.Errorf("the A class holds %.3f of the energy, want nearly all of it", row[9])
	}
	for pc, v := range row {
		if pc != 9 && v > row[9]/4 {
			t.Errorf("class %s holds %.3f against A's %.3f: the fold is scattering energy",
				ChromaNames[pc], v, row[9])
		}
	}
	var sum float64
	for _, v := range row {
		sum += v
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Errorf("a ChromaNormSum row sums to %v, want 1", sum)
	}
}

// TestChromaDetuned covers a tone off standard tuning: 20 cents sharp of A4
// still belongs to A, and retuning the reference to the instrument moves the
// class with it.
func TestChromaDetuned(t *testing.T) {
	const rate = 48000.0
	opt := ChromaOptions{Size: 8192}

	// 20 cents sharp of 440 is still A, not A#.
	sharp := 440 * math.Pow(2, 0.2/12)
	c, err := ChromaOf(tone(rate, sharp, 4*8192), rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if pc := c.PeakClass(0); pc != 9 {
		t.Errorf("%.1f Hz (20 cents sharp of A4) peaks at %s, want A", sharp, ChromaNames[pc])
	}

	// An instrument tuned to 432 is analyzed against 432: its A is A.
	c, err = ChromaOf(tone(rate, 432, 4*8192), rate, ChromaOptions{Size: 8192, A4: 432})
	if err != nil {
		t.Fatal(err)
	}
	if pc := c.PeakClass(0); pc != 9 {
		t.Errorf("432 Hz against A4=432 peaks at %s, want A", ChromaNames[pc])
	}
	// Against standard tuning that same tone is most of the way to Ab, and
	// the soft assignment says so rather than rounding it away.
	c, err = ChromaOf(tone(rate, 432, 4*8192), rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	row := c.Frames[0]
	if row[8] <= 0 || row[8] >= row[9] {
		t.Errorf("432 Hz against A4=440 splits %.3f/%.3f between Ab and A, want Ab the smaller share",
			row[8], row[9])
	}
}

// TestChromaSilence is the all-zero frame: every normalization leaves it all
// zero rather than dividing by zero.
func TestChromaSilence(t *testing.T) {
	const rate = 8000.0
	for _, norm := range []ChromaNorm{ChromaNormNone, ChromaNormSum, ChromaNormMax} {
		c, err := ChromaOf(make([]float64, 4096), rate, ChromaOptions{Size: 1024, Norm: norm})
		if err != nil {
			t.Fatal(err)
		}
		for f, row := range c.Frames {
			for pc, v := range row {
				if v != 0 || math.IsNaN(v) {
					t.Errorf("norm %d: frame %d class %d is %v, want 0", norm, f, pc, v)
				}
			}
			if pc := c.PeakClass(f); pc != -1 {
				t.Errorf("norm %d: a silent frame %d peaks at class %d, want -1", norm, f, pc)
			}
		}
	}
}

// TestChromaShortTail is the partial last frame: it is dropped, not padded,
// and a signal shorter than one frame is an error rather than a quiet frame.
func TestChromaShortTail(t *testing.T) {
	const rate = 8000.0
	x := tone(rate, 440, 1024+512)
	c, err := ChromaOf(x, rate, ChromaOptions{Size: 1024, Hop: 1024})
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Frames) != 1 {
		t.Errorf("%d frames from a frame and a half, want 1: the tail is dropped", len(c.Frames))
	}
	if _, err := ChromaOf(x[:512], rate, ChromaOptions{Size: 1024}); err == nil {
		t.Error("half a frame produced a chroma")
	}
}

// TestChromaStreamingMatchesWholeSignal is the same guarantee the spectrogram
// makes: the same samples through ChromaOf and through a builder fed in
// arbitrary pieces produce the same numbers, exactly.
func TestChromaStreamingMatchesWholeSignal(t *testing.T) {
	const rate = 8000.0
	x := testSignal(5000, rate)
	opt := ChromaOptions{Size: 256, Norm: ChromaNormSum}

	want, err := ChromaOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	for _, block := range []int{1, 2, 3, 63, 64, 65, 255, 256, 257, 1000, len(x)} {
		b, err := NewChromaBuilder(rate, opt)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < len(x); i += block {
			if err := b.Write(x[i:min(i+block, len(x))]); err != nil {
				t.Fatal(err)
			}
		}
		got, err := b.Close()
		if err != nil {
			t.Fatal(err)
		}
		if len(got.Frames) != len(want.Frames) {
			t.Fatalf("block %d: %d frames, want %d", block, len(got.Frames), len(want.Frames))
		}
		if !slices.Equal(got.Times, want.Times) {
			t.Errorf("block %d: Times differ", block)
		}
		for f := range want.Frames {
			if !slices.Equal(got.Frames[f], want.Frames[f]) {
				t.Fatalf("block %d: frame %d differs from the whole-signal result", block, f)
			}
		}
	}
}

// TestChromaFromFrames folds spectra computed elsewhere, and checks the
// input frames come through unread and unwritten.
func TestChromaFromFrames(t *testing.T) {
	const (
		rate = 48000.0
		size = 8192
	)
	half := size/2 + 1
	freqs := make([]float64, half)
	for i := range freqs {
		freqs[i] = float64(i) * rate / size
	}

	// One synthetic spectrum with all its energy on the bin nearest 440 Hz,
	// one on the bin nearest 523.25.
	frame := func(hz float64) []float64 {
		f := make([]float64, half)
		k := int(math.Round(hz * size / rate))
		f[k] = 1
		return f
	}
	frames := [][]float64{frame(440), frame(523.25)}
	before := [][]float64{slices.Clone(frames[0]), slices.Clone(frames[1])}
	times := []float64{0, 0.1}

	c, err := ChromaFromFrames(freqs, frames, times, ChromaOptions{Norm: ChromaNormMax})
	if err != nil {
		t.Fatal(err)
	}
	if pc := c.PeakClass(0); pc != 9 {
		t.Errorf("a spectrum peaked at 440 Hz folds to %s, want A", ChromaNames[pc])
	}
	if pc := c.PeakClass(1); pc != 0 {
		t.Errorf("a spectrum peaked at 523.25 Hz folds to %s, want C", ChromaNames[pc])
	}
	if !slices.Equal(c.Times, times) {
		t.Error("the times were not carried through")
	}
	for i := range frames {
		if !slices.Equal(frames[i], before[i]) {
			t.Errorf("frame %d was modified", i)
		}
	}

	// A frame of the wrong width is rejected rather than misread.
	if _, err := ChromaFromFrames(freqs, [][]float64{{1, 2, 3}}, nil, ChromaOptions{}); err == nil {
		t.Error("a frame narrower than the frequency axis was accepted")
	}
	if _, err := ChromaFromFrames(freqs, frames, []float64{0}, ChromaOptions{}); err == nil {
		t.Error("one time for two frames was accepted")
	}
}

// TestChromaFrequencyRange is MinHz and MaxHz doing their job: energy outside
// the range reaches no class at all.
func TestChromaFrequencyRange(t *testing.T) {
	const rate = 48000.0
	// A 100 Hz tone with the range starting at 200 Hz is invisible: nothing
	// but the transform's own rounding, a good thirty decades below the tone,
	// reaches any class.
	c, err := ChromaOf(tone(rate, 100, 4*8192), rate,
		ChromaOptions{Size: 8192, MinHz: 200, MaxHz: 2000})
	if err != nil {
		t.Fatal(err)
	}
	for pc, v := range c.Frames[0] {
		if v > 1e-12 {
			t.Errorf("class %d holds %v from a tone below the range", pc, v)
		}
	}
	if c.MinHz != 200 || c.MaxHz != 2000 {
		t.Errorf("the range reads %g to %g, want 200 to 2000", c.MinHz, c.MaxHz)
	}

	if _, err := NewChromaBuilder(rate, ChromaOptions{MinHz: 2000, MaxHz: 200}); err == nil {
		t.Error("an inverted range was accepted")
	}
	if _, err := NewChromaBuilder(rate, ChromaOptions{A4: -440}); err == nil {
		t.Error("a negative reference tuning was accepted")
	}
	if _, err := NewChromaBuilder(0, ChromaOptions{}); err == nil {
		t.Error("a rate of zero was accepted")
	}
	if _, err := NewChromaBuilder(rate, ChromaOptions{Norm: ChromaNorm(9)}); err == nil {
		t.Error("a normalization that does not exist was accepted")
	}
}

// TestPitchClass checks the numbering against notes whose class is not in
// dispute: C4 through B4 in order, and A4 at every octave.
func TestPitchClass(t *testing.T) {
	for pc, name := range ChromaNames {
		hz := 440 * math.Pow(2, float64(pc-9)/12) // the class in A4's octave
		if got := PitchClass(hz, 440); got != pc {
			t.Errorf("PitchClass(%.2f, 440) = %d, want %d (%s)", hz, got, pc, name)
		}
	}
	for oct := -4.0; oct <= 4; oct++ {
		if got := PitchClass(440*math.Pow(2, oct), 440); got != 9 {
			t.Errorf("A at octave %v is class %d, want 9", oct, got)
		}
	}
	if got := PitchClass(0, 440); got != -1 {
		t.Errorf("DC is class %d, want -1", got)
	}
}
