package analysis

import (
	"math"
	"math/rand/v2"
	"testing"
)

// hum builds a note with a strong second harmonic, the way a hummed or sung
// vowel has more energy at 2f0 than a pure tone does.
func hum(n int, rate, f0, second float64) []float64 {
	x := make([]float64, n)
	for i := range x {
		t := float64(i) / rate
		x[i] = 0.6*math.Sin(2*math.Pi*f0*t) + second*math.Sin(2*math.Pi*2*f0*t)
	}
	return x
}

// voicedHz collects the estimates of the voiced frames between two times.
func voicedHz(t *PitchTrack, from, to float64) []float64 {
	var out []float64
	for i, tm := range t.Times {
		if tm >= from && tm < to && t.Voiced[i] {
			out = append(out, t.Hz[i])
		}
	}
	return out
}

// TestPitchTrackFinds440UnderAStrongSecondHarmonic is the case the tracker
// exists for: the 880 Hz harmonic carries 80% of the fundamental's amplitude,
// and a peak picker would call the note an octave up.
func TestPitchTrackFinds440UnderAStrongSecondHarmonic(t *testing.T) {
	const (
		rate = 44100.0
		f0   = 440.0
	)
	x := hum(int(rate), rate, f0, 0.48)
	tr, err := PitchTrackOf(x, rate, PitchTrackOptions{MinHz: 80, MaxHz: 1000, Window: 2048})
	if err != nil {
		t.Fatal(err)
	}
	hz := voicedHz(tr, 0.1, 0.9)
	if len(hz) == 0 {
		t.Fatal("no voiced frames on a steady note")
	}
	for _, h := range hz {
		if math.Abs(h-f0) > 2 {
			t.Errorf("estimate %v Hz, want %v within 2 Hz", h, f0)
		}
		if math.Abs(h-2*f0) < 20 {
			t.Errorf("estimate %v Hz is the second harmonic, not the fundamental", h)
		}
	}
	for i, v := range tr.Voiced {
		if v && tr.Clarity[i] < 0.9 {
			t.Errorf("clarity %v on a clean synthetic note, want > 0.9", tr.Clarity[i])
		}
	}
}

// TestPitchTrackMarksSilenceUnvoiced checks that a gap in the melody is
// reported as no pitch -- Hz 0, not a repeat of the note before it -- and that
// the note after the gap is found again.
func TestPitchTrackMarksSilenceUnvoiced(t *testing.T) {
	const (
		rate = 44100.0
		seg  = 0.3
	)
	n := int(seg * rate)
	tone1 := hum(n, rate, 440, 0.3)
	tone2 := hum(n, rate, 330, 0.3)
	silence := make([]float64, n)
	noise := make([]float64, n)
	rng := rand.New(rand.NewPCG(1, 2))
	for i := range noise {
		noise[i] = 0.5 * (rng.Float64()*2 - 1)
	}
	x := append(append(append(tone1, silence...), noise...), tone2...)

	tr, err := PitchTrackOf(x, rate, PitchTrackOptions{MinHz: 80, MaxHz: 1000, Window: 2048})
	if err != nil {
		t.Fatal(err)
	}
	// Windows fully inside the silent and noise stretches must be unvoiced,
	// with Hz 0 rather than the note that came before.
	for i, tm := range tr.Times {
		inside := func(a, b float64) bool { return tm >= a+0.05 && tm < b-0.1 }
		switch {
		case inside(seg, 2*seg), inside(2*seg, 3*seg):
			if tr.Voiced[i] {
				t.Errorf("t=%.3f: voiced at %v Hz in a silent or noise stretch", tm, tr.Hz[i])
			}
			if tr.Hz[i] != 0 {
				t.Errorf("t=%.3f: unvoiced frame reports %v Hz, want 0", tm, tr.Hz[i])
			}
		}
	}
	if hz := voicedHz(tr, 0.05, seg-0.1); len(hz) == 0 {
		t.Error("the first note was never heard")
	} else {
		for _, h := range hz {
			if math.Abs(h-440) > 2 {
				t.Errorf("first note read as %v Hz, want 440", h)
			}
		}
	}
	if hz := voicedHz(tr, 3*seg+0.05, 4*seg-0.1); len(hz) == 0 {
		t.Error("the note after the silence was never heard")
	} else {
		for _, h := range hz {
			if math.Abs(h-330) > 2 {
				t.Errorf("note after silence read as %v Hz, want 330", h)
			}
		}
	}
}

// TestPitchTrackFollowsADetunedNote checks a note a quarter tone sharp does
// not snap to the nearest whole-sample period.
func TestPitchTrackFollowsADetunedNote(t *testing.T) {
	const (
		rate = 44100.0
		f0   = 442.3
	)
	x := hum(int(rate), rate, f0, 0.2)
	tr, err := PitchTrackOf(x, rate, PitchTrackOptions{MinHz: 80, MaxHz: 1000, Window: 2048})
	if err != nil {
		t.Fatal(err)
	}
	hz := voicedHz(tr, 0.1, 0.9)
	if len(hz) == 0 {
		t.Fatal("no voiced frames")
	}
	var sum float64
	for _, h := range hz {
		sum += h
	}
	if mean := sum / float64(len(hz)); math.Abs(mean-f0) > 0.5 {
		t.Errorf("mean estimate %v Hz, want %v within 0.5 Hz", mean, f0)
	}
}

// TestPitchTrackAcrossSampleRates runs the same note at three rates, each with
// a window long enough for two cycles of the range's low edge.
func TestPitchTrackAcrossSampleRates(t *testing.T) {
	for _, rate := range []float64{8000, 22050, 48000} {
		x := hum(int(rate/2), rate, 440, 0.3)
		tr, err := PitchTrackOf(x, rate, PitchTrackOptions{MinHz: 100, MaxHz: 1000})
		if err != nil {
			t.Fatalf("rate %v: %v", rate, err)
		}
		hz := voicedHz(tr, 0.05, 0.45)
		if len(hz) == 0 {
			t.Fatalf("rate %v: no voiced frames", rate)
		}
		for _, h := range hz {
			if math.Abs(h-440) > 3 {
				t.Errorf("rate %v: estimate %v Hz, want 440", rate, h)
			}
		}
	}
}

// TestPitchTrackChunkedMatchesWhole feeds the builder the same signal in
// odd-sized pieces and expects bit-identical frames.
func TestPitchTrackChunkedMatchesWhole(t *testing.T) {
	const rate = 22050.0
	x := hum(int(rate), rate, 440, 0.3)
	opt := PitchTrackOptions{MinHz: 80, MaxHz: 1000}

	whole, err := PitchTrackOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewPitchTrackBuilder(rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	for len(x) > 0 {
		n := min(777, len(x))
		if err := b.Write(x[:n]); err != nil {
			t.Fatal(err)
		}
		x = x[n:]
	}
	chunked, err := b.Close()
	if err != nil {
		t.Fatal(err)
	}
	if len(whole.Times) != len(chunked.Times) {
		t.Fatalf("chunked track has %d frames, whole has %d", len(chunked.Times), len(whole.Times))
	}
	for i := range whole.Times {
		if whole.Times[i] != chunked.Times[i] || whole.Hz[i] != chunked.Hz[i] ||
			whole.Voiced[i] != chunked.Voiced[i] || whole.Clarity[i] != chunked.Clarity[i] {
			t.Errorf("frame %d differs: whole (%v, %v, %v) vs chunked (%v, %v, %v)",
				i, whole.Times[i], whole.Hz[i], whole.Voiced[i],
				chunked.Times[i], chunked.Hz[i], chunked.Voiced[i])
		}
	}
}

// TestPitchTrackTail checks the frames a partial window at the end of the
// signal does and does not produce.
func TestPitchTrackTail(t *testing.T) {
	const rate = 22050.0
	// Hop equal to the window, so the samples left over at Close are exactly
	// the tail beyond the last full window.
	opt := PitchTrackOptions{MinHz: 100, MaxHz: 1000, Window: 1024, Hop: 1024}

	// A tail of at least two cycles of MinHz (2*221 samples) is analyzed.
	full := 8 * 1024 // samples that produce exactly 8 windows
	long := hum(full+500, rate, 440, 0.2)
	tr, err := PitchTrackOf(long, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := len(tr.Times), 9; got != want {
		t.Errorf("a 500 sample tail gave %d frames, want %d (8 full windows plus the tail)", got, want)
	}
	if !tr.Voiced[len(tr.Voiced)-1] {
		t.Error("the tail window on a steady tone should be voiced")
	}

	// A shorter tail is dropped rather than reported as unvoiced.
	short := hum(full+200, rate, 440, 0.2)
	tr, err = PitchTrackOf(short, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := len(tr.Times), 8; got != want {
		t.Errorf("a 200 sample tail gave %d frames, want %d (the tail dropped)", got, want)
	}
}

// TestPitchTrackTooShort needs at least one window before there is anything to
// say.
func TestPitchTrackTooShort(t *testing.T) {
	if _, err := PitchTrackOf(make([]float64, 100), 8000, PitchTrackOptions{MinHz: 100, MaxHz: 1000}); err == nil {
		t.Error("expected an error for less than one window")
	}
}

func TestPitchTrackValidation(t *testing.T) {
	for _, tt := range []struct {
		name string
		rate float64
		opt  PitchTrackOptions
	}{
		{"no rate", 0, PitchTrackOptions{MinHz: 80, MaxHz: 800}},
		{"NaN rate", math.NaN(), PitchTrackOptions{MinHz: 80, MaxHz: 800}},
		{"no low edge", 8000, PitchTrackOptions{MaxHz: 800}},
		{"negative low edge", 8000, PitchTrackOptions{MinHz: -80, MaxHz: 800}},
		{"empty range", 8000, PitchTrackOptions{MinHz: 800, MaxHz: 80}},
		{"NaN high edge", 8000, PitchTrackOptions{MinHz: 80, MaxHz: math.NaN()}},
		{"above Nyquist", 8000, PitchTrackOptions{MinHz: 80, MaxHz: 5000}},
		{"window too short", 8000, PitchTrackOptions{MinHz: 100, MaxHz: 800, Window: 100}},
		{"threshold above one", 8000, PitchTrackOptions{MinHz: 80, MaxHz: 800, Threshold: 1}},
		{"negative threshold", 8000, PitchTrackOptions{MinHz: 80, MaxHz: 800, Threshold: -0.1}},
		{"negative silence", 8000, PitchTrackOptions{MinHz: 80, MaxHz: 800, SilenceRMS: -1}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := NewPitchTrackBuilder(tt.rate, tt.opt); err == nil {
				t.Error("NewPitchTrackBuilder: expected an error")
			}
		})
	}
}
