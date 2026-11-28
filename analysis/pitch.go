package analysis

import (
	"fmt"
	"math"
)

// PitchTrackOptions tunes a pitch tracker.
type PitchTrackOptions struct {
	// MinHz and MaxHz bound the fundamental the tracker looks for. A hummed or
	// sung melody sits roughly between 80 and 800 Hz.
	MinHz, MaxHz float64

	// Window is the analysis window in samples. Zero selects two cycles of
	// MinHz, the shortest window that can still confirm a period at the bottom
	// of the range. A longer window steadies the estimate at the cost of
	// smearing fast melody changes.
	Window int

	// Hop is how many samples pass between windows. Zero selects Window/4.
	Hop int

	// Threshold is how deep the normalized difference has to dip before a lag
	// is accepted as a period, on a scale where 0 is a perfect match and 1 is
	// no better than chance. Zero selects 0.15.
	Threshold float64

	// SilenceRMS is the level below which a window is reported unvoiced
	// without being searched at all. Zero selects 1e-3, sixty decibels below
	// full scale.
	SilenceRMS float64
}

// PitchTrack is a monophonic fundamental frequency estimate against time.
//
// It answers the question Goertzel and ToneTrack cannot: not "how much of this
// known frequency is present" but "which frequency is present". Each window is
// searched with the YIN difference function: for every lag in the range, the
// mean squared difference between the window and itself that far back, divided
// by its running mean. The normalization is what keeps a strong second
// harmonic from being reported an octave up -- at half the true period the
// unnormalized difference dips, but so does everything around it, and the
// ratio does not.
type PitchTrack struct {
	Rate         float64
	MinHz, MaxHz float64
	Window, Hop  int

	// Times is the start time of each window in seconds. Hz is the estimated
	// fundamental, 0 in an unvoiced window rather than a repeat of the last
	// voiced estimate. Clarity is 1 minus the normalized difference at the
	// chosen lag, so 1 is a perfect period and an unvoiced window has 0.
	Times   []float64
	Hz      []float64
	Clarity []float64
	Voiced  []bool

	// Frames is how many windows were examined, VoicedFrames how many of them
	// held a stable period.
	Frames       int64
	VoicedFrames int64

	Warnings []string
}

// PitchTrackBuilder computes a PitchTrack from a signal handed over a piece at
// a time.
type PitchTrackBuilder struct {
	rate   float64
	opt    PitchTrackOptions
	window int
	hop    int
	tauMin int
	tauMax int

	threshold float64
	silence   float64

	ring  []float64
	have  int
	drop  int64
	start int64

	diff []float64 // difference function over lags 1..tauMax
	cmnd []float64 // its cumulative mean normalized form

	times   []float64
	hz      []float64
	clarity []float64
	voiced  []bool

	voicedFrames int64
}

// NewPitchTrackBuilder starts a pitch track.
func NewPitchTrackBuilder(rate float64, opt PitchTrackOptions) (*PitchTrackBuilder, error) {
	if !(rate > 0) {
		return nil, fmt.Errorf("analysis: a sample rate of %g", rate)
	}
	if !(opt.MinHz > 0) {
		return nil, fmt.Errorf("analysis: a pitch range needs a positive low edge, got %g Hz", opt.MinHz)
	}
	if !(opt.MaxHz > opt.MinHz) {
		return nil, fmt.Errorf("analysis: a pitch range of %g to %g Hz is empty", opt.MinHz, opt.MaxHz)
	}
	if opt.MaxHz > rate/2 {
		return nil, fmt.Errorf("analysis: a pitch of %g Hz is above half the sample rate of %g", opt.MaxHz, rate)
	}
	tauMax := int(math.Ceil(rate / opt.MinHz))
	tauMin := int(math.Floor(rate / opt.MaxHz))
	window := opt.Window
	if window == 0 {
		window = 2 * tauMax
	}
	if window < 2*tauMax {
		return nil, fmt.Errorf("analysis: a window of %d samples holds less than two cycles of %g Hz at %g Hz", window, opt.MinHz, rate)
	}
	hop := opt.Hop
	if hop <= 0 {
		hop = max(1, window/4)
	}
	threshold := opt.Threshold
	if threshold == 0 {
		threshold = 0.15
	}
	if threshold < 0 || threshold >= 1 {
		return nil, fmt.Errorf("analysis: a pitch threshold of %g is outside [0, 1)", threshold)
	}
	silence := opt.SilenceRMS
	if silence == 0 {
		silence = 1e-3
	}
	if silence < 0 {
		return nil, fmt.Errorf("analysis: a negative silence level of %g", silence)
	}

	return &PitchTrackBuilder{
		rate: rate, opt: opt,
		window: window, hop: hop, tauMin: tauMin, tauMax: tauMax,
		threshold: threshold, silence: silence,
		ring: make([]float64, window),
		diff: make([]float64, tauMax+1),
		cmnd: make([]float64, tauMax+1),
	}, nil
}

// Reset clears the accumulated frames, so the builder starts a new signal.
func (b *PitchTrackBuilder) Reset() {
	// The options were validated when this builder was made.
	n, err := NewPitchTrackBuilder(b.rate, b.opt)
	if err != nil {
		return
	}
	*b = *n
}

// Write adds samples.
func (b *PitchTrackBuilder) Write(x []float64) error {
	for len(x) > 0 {
		if b.drop > 0 {
			n := min(b.drop, int64(len(x)))
			x = x[n:]
			b.drop -= n
			continue
		}
		n := copy(b.ring[b.have:b.window], x)
		b.have += n
		x = x[n:]
		if b.have < b.window {
			return nil
		}
		b.emit(b.ring[:b.window])
		b.start += int64(b.hop)
		if b.hop < b.have {
			copy(b.ring, b.ring[b.hop:b.have])
			b.have -= b.hop
		} else {
			b.drop = int64(b.hop - b.have)
			b.have = 0
		}
	}
	return nil
}

// emit analyzes one window, which may be shorter than window on the tail of
// the signal.
func (b *PitchTrackBuilder) emit(w []float64) {
	hz, clarity, voiced := 0.0, 0.0, false
	if rms(w) > b.silence {
		hz, clarity, voiced = b.find(w)
	}
	b.times = append(b.times, float64(b.start)/b.rate)
	b.hz = append(b.hz, hz)
	b.clarity = append(b.clarity, clarity)
	b.voiced = append(b.voiced, voiced)
	if voiced {
		b.voicedFrames++
	}
}

// rms is the root mean square about the window's own mean, so a DC offset does
// not read as signal.
func rms(w []float64) float64 {
	var sum, sumSq float64
	for _, v := range w {
		sum += v
		sumSq += v * v
	}
	n := float64(len(w))
	// Rounding can leave a hair below zero on a constant window.
	return math.Sqrt(max(sumSq/n-sum*sum/(n*n), 0))
}

// find runs the difference function over one window and returns the
// fundamental and its clarity, or voiced=false when no lag dips deep enough.
func (b *PitchTrackBuilder) find(w []float64) (hz, clarity float64, voiced bool) {
	n := len(w)
	tauMax := min(b.tauMax, n/2)

	// The difference function compares the window with itself tau samples
	// back. A DC offset cancels in the subtraction, so none is removed.
	for tau := 1; tau <= tauMax; tau++ {
		var d float64
		for j := 0; j+tau < n; j++ {
			diff := w[j] - w[j+tau]
			d += diff * diff
		}
		b.diff[tau] = d
	}

	// The cumulative mean normalized difference divides each lag's difference
	// by the mean of all differences up to it, which discounts the dip every
	// difference function shows at small lags.
	b.cmnd[0] = 1
	var run float64
	for tau := 1; tau <= tauMax; tau++ {
		run += b.diff[tau]
		if run == 0 {
			b.cmnd[tau] = 1
		} else {
			b.cmnd[tau] = b.diff[tau] * float64(tau) / run
		}
	}

	// The first lag under the threshold is the period, walked to the bottom of
	// its dip. Taking the first rather than the deepest is what keeps a strong
	// second harmonic from being chosen: the true period is the longer lag.
	tau := -1
	for t := b.tauMin; t <= tauMax; t++ {
		if b.cmnd[t] < b.threshold {
			for t+1 <= tauMax && b.cmnd[t+1] < b.cmnd[t] {
				t++
			}
			tau = t
			break
		}
	}
	if tau < 0 {
		return 0, 0, false
	}

	// A parabola through the dip and its neighbors gives a sub-sample lag,
	// which is what keeps a note a quarter tone off a sample multiple from
	// reading as a step to the nearest lag.
	lag := float64(tau)
	if tau > 1 && tau < tauMax {
		a, c, d := b.cmnd[tau-1], b.cmnd[tau], b.cmnd[tau+1]
		if den := a - 2*c + d; den > 0 {
			lag = float64(tau) + (a-d)/(2*den)
		}
	}
	return b.rate / lag, 1 - b.cmnd[tau], true
}

// Close finishes the track. A tail of at least two cycles of MinHz is analyzed
// at its own length; anything shorter cannot confirm a period at the bottom of
// the range and is dropped rather than reported as unvoiced.
func (b *PitchTrackBuilder) Close() (*PitchTrack, error) {
	if b.have >= 2*b.tauMax {
		b.emit(b.ring[:b.have])
	}
	if len(b.times) == 0 {
		return nil, fmt.Errorf("analysis: fewer samples than one %d sample pitch window", b.window)
	}
	t := &PitchTrack{
		Rate: b.rate, MinHz: b.opt.MinHz, MaxHz: b.opt.MaxHz,
		Window: b.window, Hop: b.hop,
		Times:        b.times,
		Hz:           b.hz,
		Clarity:      b.clarity,
		Voiced:       b.voiced,
		Frames:       int64(len(b.times)),
		VoicedFrames: b.voicedFrames,
	}
	if b.voicedFrames == 0 {
		t.Warnings = append(t.Warnings,
			"no window had a stable period: the signal is silent, noise, or pitched outside the range")
	}
	return t, nil
}

// PitchTrackOf is the whole-signal form.
func PitchTrackOf(x []float64, rate float64, opt PitchTrackOptions) (*PitchTrack, error) {
	b, err := NewPitchTrackBuilder(rate, opt)
	if err != nil {
		return nil, err
	}
	if err := b.Write(x); err != nil {
		return nil, err
	}
	return b.Close()
}
