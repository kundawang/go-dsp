package analysis

import (
	"math"
	"slices"
	"testing"
)

// voicing adds a synthetic voiced sound over [from, to) seconds: a harmonic
// stack with a 150 Hz fundamental whose harmonics fall off as 1/k, which is the
// spectrum a vowel has and the reason its flatness is far below a noise's. The
// phases are spread so the waveform is not a bare pulse train.
func voicing(x []float64, rate, from, to, amp float64) {
	n0 := max(0, int(math.Round(from*rate)))
	n1 := min(len(x), int(math.Round(to*rate)))
	for i := n0; i < n1; i++ {
		t := float64(i) / rate
		var v float64
		for k := 1; k <= 12; k++ {
			v += amp / float64(k) * math.Sin(2*math.Pi*150*float64(k)*t+0.7*float64(k))
		}
		x[i] += v
	}
}

// noise adds deterministic white noise over [from, to) seconds at amp. It is a
// linear congruential generator rather than math/rand, so every architecture and
// every Go release sees the same samples.
func noise(x []float64, rate, from, to, amp float64, seed uint64) {
	s := seed
	rnd := func() float64 {
		s = s*6364136223846793005 + 1442695040888963407
		return float64(s>>12)/float64(uint64(1)<<52)*2 - 1
	}
	n0 := max(0, int(math.Round(from*rate)))
	n1 := min(len(x), int(math.Round(to*rate)))
	for i := range x {
		v := amp * rnd()
		if i >= n0 && i < n1 {
			x[i] += v
		}
	}
}

// dialogueSignal is the fixture: room tone throughout, a voiced phrase with a
// short pause inside it, a second phrase, and a loud noise burst that must not
// be mistaken for either.
func dialogueSignal(rate float64) []float64 {
	const secs = 4
	x := make([]float64, int(secs*rate))
	noise(x, rate, 0, secs, 0.003, 1)
	voicing(x, rate, 0.5, 1.5, 0.12)
	voicing(x, rate, 2.0, 2.25, 0.12)
	voicing(x, rate, 2.37, 2.6, 0.12)
	noise(x, rate, 3.2, 3.4, 0.08, 90)
	return x
}

func segmentsIn(segments []Segment, rate float64) [][2]float64 {
	out := make([][2]float64, len(segments))
	for i, s := range segments {
		out[i] = [2]float64{float64(s.Start) / rate, float64(s.End) / rate}
	}
	return out
}

// TestVoiceActivityFixedInterval checks the segmentation against a signal
// built to a known timetable: a voiced phrase between two stretches of room
// tone, with a low level of noise laid over everything including the speech.
//
// The interval is allowed half a frame -- the hop -- at each edge. That is the
// analysis's resolution and not slack: a frame either has the syllable in it or
// it does not, and the boundary can only fall where a frame boundary does.
func TestVoiceActivityFixedInterval(t *testing.T) {
	const (
		rate     = 8000.0
		from, to = 1.0, 2.0
		frameSec = 0.02
	)
	x := make([]float64, int(3*rate))
	noise(x, rate, 0, 3, 0.003, 11)
	voicing(x, rate, from, to, 0.12)

	v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(v.Segments) != 1 {
		t.Fatalf("%d segments %v, want one", len(v.Segments), segmentsIn(v.Segments, rate))
	}
	s := v.Segments[0]
	hop := int(math.Round(frameSec / 2 * rate))
	for _, c := range []struct {
		name string
		got  int64
		want int64
	}{
		{"start", s.Start, int64(from * rate)},
		{"end", s.End, int64(to * rate)},
	} {
		if d := c.got - c.want; d < -int64(hop) || d > int64(hop) {
			t.Errorf("%s at sample %d (%.4f s), want %d (%.4f s) within %d samples",
				c.name, c.got, float64(c.got)/rate, c.want, float64(c.want)/rate, hop)
		}
	}
	if v.Samples != int64(3*rate) {
		t.Errorf("samples %d, want %d", v.Samples, int64(3*rate))
	}
	if got, want := v.SpeechSamples(), s.Samples(); got != want {
		t.Errorf("speech samples %d, want %d", got, want)
	}
}

// TestVoiceActivityNoiseIsNotSpeech requires that noise never opens a segment,
// however loud: a burst well above the room tone is the case a level meter
// alone gets wrong, and the flatness test is the whole reason the detector has
// one. The burst is swept across the band a syllable occupies so this is not a
// lucky amplitude.
func TestVoiceActivityNoiseIsNotSpeech(t *testing.T) {
	const rate = 8000.0
	for _, amp := range []float64{0.005, 0.02, 0.05, 0.2, 0.5} {
		x := make([]float64, int(3*rate))
		noise(x, rate, 0, 3, 0.002, 21)
		noise(x, rate, 1.0, 2.0, amp, 22)
		v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if len(v.Segments) != 0 {
			t.Errorf("noise at %g produced %v", amp, segmentsIn(v.Segments, rate))
		}
	}
}

// TestVoiceActivityDialogue is the fixture over a whole recording: two phrases,
// the second split by a pause shorter than the merge gap and so reported as one
// segment, and a loud noise burst that is reported as nothing.
func TestVoiceActivityDialogue(t *testing.T) {
	const rate = 8000.0
	v, err := VoiceActivityOf(dialogueSignal(rate), rate, VoiceActivityOptions{})
	if err != nil {
		t.Fatal(err)
	}
	got := segmentsIn(v.Segments, rate)
	want := [][2]float64{{0.5, 1.5}, {2.0, 2.6}}
	if len(got) != len(want) {
		t.Fatalf("%d segments %v, want %v", len(got), got, want)
	}
	for i := range want {
		if math.Abs(got[i][0]-want[i][0]) > 0.03 || math.Abs(got[i][1]-want[i][1]) > 0.03 {
			t.Errorf("segment %d is %.3f..%.3f s, want %.3f..%.3f s within 30 ms",
				i, got[i][0], got[i][1], want[i][0], want[i][1])
		}
	}
}

// TestVoiceActivityChunking requires the whole-signal form and every way of
// cutting the same samples into pieces to agree exactly. It is the property the
// streaming builder exists for: a file read in blocks of a megabyte and one
// held in memory must give the editor the same cuts.
func TestVoiceActivityChunking(t *testing.T) {
	const rate = 11025.0
	x := dialogueSignal(rate)

	whole, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(whole.Segments) == 0 {
		t.Fatal("the fixture produced no segments, so this compares nothing")
	}

	for _, size := range []int{1, 7, 63, 129, 160, 1000, 4096, 1 << 20} {
		b, err := NewVoiceActivityBuilder(rate, VoiceActivityOptions{})
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < len(x); i += size {
			if err := b.Write(x[i:min(len(x), i+size)]); err != nil {
				t.Fatal(err)
			}
		}
		v, err := b.Close()
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(v.Segments, whole.Segments) {
			t.Errorf("blocks of %d gave %v, want %v", size, v.Segments, whole.Segments)
		}
		if v.Samples != whole.Samples || v.Rate != whole.Rate {
			t.Errorf("blocks of %d gave %d samples at %g Hz, want %d at %g",
				size, v.Samples, v.Rate, whole.Samples, whole.Rate)
		}
	}
}

// TestVoiceActivityRates requires the same timetable at every sample rate. The
// options are in seconds, so a voice and a silence that are a second long at
// 8 kHz must still be found at 96 kHz. A frame is as long in seconds as the
// options ask, so the tolerance is that frame: a frame either contains the
// syllable or it does not, and the boundary can only fall where a frame
// boundary does. At a low rate the frame is held at its minimum in samples,
// which is longer in seconds there than the 20 ms asked for.
func TestVoiceActivityRates(t *testing.T) {
	for _, rate := range []float64{2000, 8000, 11025, 16000, 22050, 44100, 48000, 96000} {
		x := make([]float64, int(3*rate))
		noise(x, rate, 0, 3, 0.003, 5)
		voicing(x, rate, 0.8, 2.2, 0.1)
		v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
		if err != nil {
			t.Fatalf("%g Hz: %v", rate, err)
		}
		if len(v.Segments) != 1 {
			t.Errorf("%g Hz: %d segments %v, want one", rate, len(v.Segments), segmentsIn(v.Segments, rate))
			continue
		}
		tol := float64(max(int(math.Round(0.02*rate)), minActivityFrame)) / rate
		got := segmentsIn(v.Segments, rate)[0]
		if math.Abs(got[0]-0.8) > tol || math.Abs(got[1]-2.2) > tol {
			t.Errorf("%g Hz: %.4f..%.4f s, want 0.80..2.20 within %.0f ms", rate, got[0], got[1], tol*1000)
		}
	}
}

// TestVoiceActivityGradientNoise runs the detector through a noise floor that
// rises by 40 dB during the recording, with the voice laid on top of it. A
// fixed threshold above the opening floor would lose the voice to the noise;
// a tracked floor does not.
func TestVoiceActivityGradientNoise(t *testing.T) {
	const rate = 16000.0
	const secs = 6
	x := make([]float64, int(secs*rate))
	s := uint64(3)
	for i := range x {
		s = s*6364136223846793005 + 1442695040888963407
		r := float64(s>>12)/float64(uint64(1)<<52)*2 - 1
		amp := 0.0005 * math.Pow(0.05/0.0005, float64(i)/float64(len(x)))
		x[i] = amp * r
	}
	voicing(x, rate, 2.0, 3.0, 0.1)

	v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(v.Segments) != 1 {
		t.Fatalf("%d segments %v, want one", len(v.Segments), segmentsIn(v.Segments, rate))
	}
	got := segmentsIn(v.Segments, rate)[0]
	if math.Abs(got[0]-2.0) > 0.04 || math.Abs(got[1]-3.0) > 0.04 {
		t.Errorf("%.4f..%.4f s, want 2.00..3.00 within 40 ms", got[0], got[1])
	}
}

// TestVoiceActivityTail requires a voice that runs to the last sample to be
// reported to that sample. The partial frame on Close is what makes the last
// syllable count rather than being cut short a hop early.
func TestVoiceActivityTail(t *testing.T) {
	const rate = 16000.0
	for _, extra := range []int{0, 1, 40, 79, 80, 81, 159, 160, 161, 400} {
		n := int(1.5*rate) + extra
		x := make([]float64, n)
		noise(x, rate, 0, 10, 0.003, 5)
		voicing(x, rate, 0.3, 10, 0.1)
		v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
		if err != nil {
			t.Fatalf("tail %d: %v", extra, err)
		}
		if len(v.Segments) != 1 {
			t.Errorf("tail %d: %d segments %v, want one", extra, len(v.Segments), segmentsIn(v.Segments, rate))
			continue
		}
		if got := v.Segments[0].End; got != int64(n) {
			t.Errorf("tail %d: segment ends at %d, want the last sample %d", extra, got, n)
		}
		if got := float64(v.Segments[0].Start) / rate; math.Abs(got-0.3) > 0.03 {
			t.Errorf("tail %d: segment starts at %.4f s, want 0.3", extra, got)
		}
	}

	// A tail shorter than a hop is not analyzed, and the segment still ends at
	// the last sample: the alternative is dropping real speech from the end of
	// the file to satisfy a frame length that cannot hold a spectrum anyway.
	for _, extra := range []int{1, 40, 79} {
		n := int(1.5*rate) + extra
		x := make([]float64, n)
		noise(x, rate, 0, 10, 0.003, 5)
		voicing(x, rate, 0.3, 10, 0.1)
		v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
		if err != nil {
			t.Fatalf("short tail %d: %v", extra, err)
		}
		if len(v.Segments) != 1 || v.Segments[0].End != int64(n) {
			t.Errorf("short tail %d: %v, want one segment to sample %d", extra, v.Segments, n)
		}
	}
}

// TestVoiceActivitySilence requires exact zeros -- digital silence, which is
// not the same as a quiet room -- to have no segments rather than a segment
// spanning the whole file, and no division by a zero floor. A short signal that
// never fills a frame is not an analysis of nothing either.
func TestVoiceActivitySilence(t *testing.T) {
	for _, n := range []int{0, 1, 100, 1000, 8000, 80000} {
		x := make([]float64, n)
		v, err := VoiceActivityOf(x, 8000, VoiceActivityOptions{})
		if n == 0 {
			if err == nil {
				t.Error("no samples should be an error")
			}
			continue
		}
		if err != nil {
			t.Fatalf("n=%d: %v", n, err)
		}
		if len(v.Segments) != 0 {
			t.Errorf("n=%d: %v, want no segments", n, v.Segments)
		}
		if v.Samples != int64(n) {
			t.Errorf("n=%d: Samples %d", n, v.Samples)
		}
		if got := v.SpeechSamples(); got != 0 {
			t.Errorf("n=%d: %d speech samples, want 0", n, got)
		}
	}
}

// TestVoiceActivityOptionsRejected covers the option combinations that cannot
// mean anything, so a caller learns about them at construction rather than
// from a segmentation that quietly does nothing.
func TestVoiceActivityOptionsRejected(t *testing.T) {
	for _, c := range []struct {
		name string
		rate float64
		opt  VoiceActivityOptions
	}{
		{"rate", 0, VoiceActivityOptions{}},
		{"negative rate", -8000, VoiceActivityOptions{}},
		{"release above onset", 8000, VoiceActivityOptions{OnsetDB: 3, ReleaseDB: 6}},
		{"flatness above one", 8000, VoiceActivityOptions{MaxFlatness: 1.5}},
	} {
		if _, err := NewVoiceActivityBuilder(c.rate, c.opt); err == nil {
			t.Errorf("%s: no error", c.name)
		}
	}

	// A release at or below the onset is the hysteresis and is accepted; equal
	// thresholds are a level gate without one, which is a legitimate choice.
	for _, opt := range []VoiceActivityOptions{
		{OnsetDB: 6, ReleaseDB: 6},
		{OnsetDB: 12, ReleaseDB: 3},
		{MaxFlatness: 1},
	} {
		if _, err := NewVoiceActivityBuilder(8000, opt); err != nil {
			t.Errorf("%+v: %v", opt, err)
		}
	}
}

// TestVoiceActivityReset requires a reset builder to reproduce its first result
// exactly, as every builder in this package does.
func TestVoiceActivityReset(t *testing.T) {
	const rate = 8000.0
	x := dialogueSignal(rate)
	b, err := NewVoiceActivityBuilder(rate, VoiceActivityOptions{})
	if err != nil {
		t.Fatal(err)
	}
	run := func() *VoiceActivity {
		for _, blk := range unevenBlocks(x) {
			if err := b.Write(blk); err != nil {
				t.Fatal(err)
			}
		}
		v, err := b.Close()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	first := run()
	b.Reset()
	again := run()
	if !slices.Equal(first.Segments, again.Segments) || first.Samples != again.Samples {
		t.Errorf("after Reset the result differs\nfirst: %+v\nagain: %+v", first, again)
	}
	if len(first.Segments) == 0 {
		t.Fatal("the fixture produced no segments, so this compares nothing")
	}
}

// TestVoiceActivityLeavesLevelAlone requires that segmenting a signal does not
// disturb the existing level meter: the two are separate single-pass
// accumulators and a caller may run both over the same blocks, so the level
// computed alongside the segmentation must be bit-identical to the level
// computed on its own.
func TestVoiceActivityLeavesLevelAlone(t *testing.T) {
	const rate = 8000.0
	x := dialogueSignal(rate)
	opt := LevelOptions{WindowSec: 0.02, Columns: 64}

	want, err := LevelOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}

	vb, err := NewVoiceActivityBuilder(rate, VoiceActivityOptions{})
	if err != nil {
		t.Fatal(err)
	}
	lb, err := NewLevelBuilder(rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	for _, blk := range unevenBlocks(x) {
		if err := vb.Write(blk); err != nil {
			t.Fatal(err)
		}
		if err := lb.Write(blk); err != nil {
			t.Fatal(err)
		}
	}
	got, err := lb.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Times, want.Times) ||
		!slices.Equal(got.RMSDB, want.RMSDB) ||
		!slices.Equal(got.PeakDB, want.PeakDB) ||
		!slices.Equal(got.CrestDB, want.CrestDB) {
		t.Error("the level computed alongside a segmentation differs from one computed alone")
	}
	if _, err := vb.Close(); err != nil {
		t.Fatal(err)
	}
}

// TestMergeSegments pins the merge and the half-open convention on their own:
// a pause exactly as long as the gap is a pause, and one sample shorter is
// folded in. Without the second the merge would be a coincidence of frame
// alignment rather than a rule.
func TestMergeSegments(t *testing.T) {
	in := []Segment{{0, 100}, {150, 200}, {260, 300}}
	got := mergeSegments(in, 50)
	want := []Segment{{0, 200}, {260, 300}}
	if !slices.Equal(got, want) {
		t.Errorf("gap 50 gave %v, want %v", got, want)
	}
	// Nothing to merge returns the input, and an empty input is not a panic.
	if got := mergeSegments(in[:1], 50); !slices.Equal(got, in[:1]) {
		t.Errorf("single segment gave %v, want %v", got, in[:1])
	}
	if got := mergeSegments(nil, 50); got != nil {
		t.Errorf("nil gave %v, want nil", got)
	}
}

// TestVoiceActivityOpeningOnSpeech starts the recording inside a syllable, with
// little silence to seed from. The floor must come from the room tone that is
// there and the syllable must still be found, which is what the minimum-of-the-
// opening seed is for; taking the mean would make the syllable its own floor.
func TestVoiceActivityOpeningOnSpeech(t *testing.T) {
	const rate = 8000.0
	for _, secs := range []float64{0.4, 1.0, 3.0} {
		x := make([]float64, int(secs*rate))
		noise(x, rate, 0, secs, 0.002, 3)
		voicing(x, rate, 0, 0.2, 0.12)
		v, err := VoiceActivityOf(x, rate, VoiceActivityOptions{})
		if err != nil {
			t.Fatalf("%g s: %v", secs, err)
		}
		if len(v.Segments) != 1 {
			t.Errorf("%g s: %v, want one segment from the opening", secs, segmentsIn(v.Segments, rate))
			continue
		}
		got := v.Segments[0]
		if got.Start != 0 {
			t.Errorf("%g s: segment starts at %d, want 0", secs, got.Start)
		}
		if end := float64(got.End) / rate; math.Abs(end-0.2) > 0.03 {
			t.Errorf("%g s: segment ends at %.4f s, want 0.2", secs, end)
		}
	}
}
