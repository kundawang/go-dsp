package analysis

import (
	"math"
	"slices"
	"testing"
)

// TestMelSpectrogramStreamingMatchesWholeSignal is the same guarantee the
// Spectrogram makes: the same samples through MelSpectrogramOf and through a
// builder fed in arbitrary pieces produce exactly the same numbers.
func TestMelSpectrogramStreamingMatchesWholeSignal(t *testing.T) {
	const rate = 8000
	x := testSignal(5000, rate)
	opt := MelOptions{Size: 256, Bands: 24}

	want, err := MelSpectrogramOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}

	hop := 256 / 4
	for _, block := range []int{1, 2, 3, hop - 1, hop, hop + 1, 255, 256, 257, 1000, len(x)} {
		b, err := NewMelSpectrogramBuilder(rate, opt)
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
		if got.Peak != want.Peak {
			t.Errorf("block %d: Peak = %v, want %v", block, got.Peak, want.Peak)
		}
		if !slices.Equal(got.Times, want.Times) {
			t.Errorf("block %d: Times differ", block)
		}
		if !slices.Equal(got.Mels, want.Mels) {
			t.Errorf("block %d: Mels differ", block)
		}
		for f := range want.Frames {
			if !slices.Equal(got.Frames[f], want.Frames[f]) {
				t.Fatalf("block %d: frame %d differs from the whole-signal result", block, f)
			}
		}
	}
}

// TestMelSpectrogramTone checks a fixed sample: a 1 kHz sine at 8 kHz. The
// loudest band has to be the one whose center is nearest 1 kHz, in every
// frame, at the times the hop says, with the bands far from the tone down at
// the window's leakage floor.
func TestMelSpectrogramTone(t *testing.T) {
	const (
		rate = 8000.0
		size = 256
		hop  = 64
	)
	x := make([]float64, 4*size)
	for i := range x {
		x[i] = 0.5 * math.Cos(2*math.Pi*1000*float64(i)/rate)
	}
	sg, err := MelSpectrogramOf(x, rate, MelOptions{Size: size, Hop: hop, Bands: 32})
	if err != nil {
		t.Fatal(err)
	}

	// The band nearest 1 kHz is the one the tone has to light up.
	want := 0
	for i, f := range sg.Mels {
		if math.Abs(f-1000) < math.Abs(sg.Mels[want]-1000) {
			want = i
		}
	}
	if math.Abs(sg.Mels[want]-1000) > 100 {
		t.Fatalf("no band near 1 kHz; the closest is %v Hz", sg.Mels[want])
	}

	if len(sg.Frames) != (len(x)-size)/hop+1 {
		t.Fatalf("%d frames, want %d", len(sg.Frames), (len(x)-size)/hop+1)
	}
	for i, tm := range sg.Times {
		if exp := float64(i*hop) / rate; math.Abs(tm-exp) > 1e-12 {
			t.Fatalf("Times[%d] = %v, want %v", i, tm, exp)
		}
	}

	for f, row := range sg.Frames {
		peak := 0
		for i := range row {
			if row[i] > row[peak] {
				peak = i
			}
		}
		if peak != want {
			t.Fatalf("frame %d peaks in band %d (%v Hz), want band %d (%v Hz)",
				f, peak, sg.Mels[peak], want, sg.Mels[want])
		}
		// A steady tone reads the same in every frame: the peak is the
		// sine's power, 0.5^2 summed into the bands its triangle touches.
		if got := row[peak]; math.Abs(got-sg.Peak) > 1e-9 {
			t.Errorf("frame %d peaks at %v dB, the first frame's %v", f, got, sg.Peak)
		}
		// Bands well clear of the tone see only the window's leakage.
		for i := range row {
			if math.Abs(sg.Mels[i]-1000) > 500 && row[i] > sg.Peak-60 {
				t.Errorf("frame %d band %d (%v Hz) reads %v dB, within 60 dB of the %v dB peak",
					f, i, sg.Mels[i], row[i], sg.Peak)
			}
		}
	}
}

// TestMelSpectrogramSilence checks the floor: silence is not a NaN or an
// infinity, it is the floor, in every band of every frame.
func TestMelSpectrogramSilence(t *testing.T) {
	sg, err := MelSpectrogramOf(make([]float64, 1000), 8000, MelOptions{Size: 256, Bands: 16})
	if err != nil {
		t.Fatal(err)
	}
	if sg.Peak != sg.Floor {
		t.Errorf("silence peaked at %v dB, want the %v floor", sg.Peak, sg.Floor)
	}
	for f, row := range sg.Frames {
		for i, db := range row {
			if db != sg.Floor {
				t.Fatalf("frame %d band %d reads %v dB, want the %v floor", f, i, db, sg.Floor)
			}
		}
	}
}

// TestMelSpectrogramShortTail checks that a tail shorter than one frame is
// dropped, as the Spectrogram drops it, and that less than one frame of
// signal is an error rather than an empty result.
func TestMelSpectrogramShortTail(t *testing.T) {
	const rate = 8000
	x := testSignal(300, rate)
	opt := MelOptions{Size: 256, Bands: 16}

	whole, err := MelSpectrogramOf(x[:256], rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	tailed, err := MelSpectrogramOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(tailed.Frames) != 1 || len(whole.Frames) != 1 {
		t.Fatalf("%d and %d frames, want 1 each", len(tailed.Frames), len(whole.Frames))
	}
	if !slices.Equal(tailed.Frames[0], whole.Frames[0]) {
		t.Error("the 44 sample tail changed the one full frame")
	}

	if _, err := MelSpectrogramOf(x[:255], rate, opt); err == nil {
		t.Error("255 samples against a 256 point frame produced a spectrogram")
	}
}

// TestMelSpectrogramInvalid checks the configurations that cannot produce a
// meaningful filter bank and have to be errors at construction.
func TestMelSpectrogramInvalid(t *testing.T) {
	for _, tc := range []struct {
		name string
		rate float64
		opt  MelOptions
	}{
		{"no rate", 0, MelOptions{}},
		{"one point", 8000, MelOptions{Size: 1}},
		{"negative bands", 8000, MelOptions{Bands: -1}},
		{"negative minimum", 8000, MelOptions{MinFreq: -100}},
		{"maximum past Nyquist", 8000, MelOptions{MaxFreq: 4001}},
		{"empty range", 8000, MelOptions{MinFreq: 2000, MaxFreq: 2000}},
		{"inverted range", 8000, MelOptions{MinFreq: 3000, MaxFreq: 1000}},
		// 33 bins cannot fill 1000 triangles.
		{"unresolvable bands", 8000, MelOptions{Size: 64, Bands: 1000}},
	} {
		if _, err := NewMelSpectrogramBuilder(tc.rate, tc.opt); err == nil {
			t.Errorf("%s: accepted", tc.name)
		}
	}
}

// TestMelSpectrogramMelScale pins the scale the bands are laid out on: the
// HTK mel, a thousand mel at a kilohertz, invertible and monotonic.
func TestMelSpectrogramMelScale(t *testing.T) {
	if got := melOf(1000); math.Abs(got-1000) > 1 {
		t.Errorf("1 kHz is %v mel, want about a thousand", got)
	}
	for _, f := range []float64{0, 20, 300, 1000, 4000, 12000} {
		if got := hzOfMel(melOf(f)); math.Abs(got-f) > 1e-9 {
			t.Errorf("melOf(%v) inverts to %v", f, got)
		}
	}
	mels := []float64{melOf(0), melOf(100), melOf(1000), melOf(4000)}
	if !slices.IsSorted(mels) {
		t.Error("the mel scale is not monotonic")
	}
}

// TestMelSpectrogramBandLayout checks the bands themselves: evenly spaced in
// mel, covering the requested range, and labeled in Hz.
func TestMelSpectrogramBandLayout(t *testing.T) {
	sg, err := MelSpectrogramOf(make([]float64, 256), 8000,
		MelOptions{Size: 256, Bands: 20, MinFreq: 300, MaxFreq: 3400})
	if err != nil {
		t.Fatal(err)
	}
	if len(sg.Mels) != 20 {
		t.Fatalf("%d bands, want 20", len(sg.Mels))
	}
	step := melOf(sg.Mels[1]) - melOf(sg.Mels[0])
	for i := 1; i < len(sg.Mels); i++ {
		if got := melOf(sg.Mels[i]) - melOf(sg.Mels[i-1]); math.Abs(got-step) > 1e-9 {
			t.Errorf("bands %d and %d are %v mel apart, the first two are %v", i-1, i, got, step)
		}
	}
	// The outer vertices sit on the requested limits, so the first and last
	// centers are one step in from them.
	if lo := melOf(sg.Mels[0]) - step; math.Abs(lo-melOf(300)) > 1e-9 {
		t.Errorf("the bank starts at %v mel, want %v", lo, melOf(300))
	}
	if hi := melOf(sg.Mels[19]) + step; math.Abs(hi-melOf(3400)) > 1e-9 {
		t.Errorf("the bank ends at %v mel, want %v", hi, melOf(3400))
	}
}
