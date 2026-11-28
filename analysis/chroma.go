package analysis

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"samuelks.com/dsp"
)

// ChromaNorm selects how one frame's twelve pitch-class energies are
// normalized before they are stored.
type ChromaNorm int

const (
	// ChromaNormNone keeps the raw energies, which is what comparing absolute
	// level across frames wants.
	ChromaNormNone ChromaNorm = iota

	// ChromaNormSum scales each frame so its twelve classes sum to one: the
	// frame is a distribution over pitch classes, and a louder passage does
	// not dominate a quieter one. A silent frame stays all zero rather than
	// becoming a row of NaN.
	ChromaNormSum

	// ChromaNormMax scales each frame so its strongest class is one, which is
	// what reading the peak class off every frame wants. A silent frame stays
	// all zero.
	ChromaNormMax
)

// ChromaOptions tunes a chroma analysis. The zero value is the default
// throughout.
type ChromaOptions struct {
	// Size is the transform length, rounded up to a power of two. Zero selects
	// 2048, which at 48 kHz is a 43 ms frame with 23 Hz bins -- fine above a
	// few hundred Hz, and the reason MinHz exists.
	Size int

	// Hop between frames. Zero selects Size/4.
	Hop int

	// Window is applied to each frame. Nil selects the Kaiser this package
	// uses for analysis. The window is what bounds how far one tone's energy
	// leaks into the neighboring pitch classes.
	Window func([]float64)

	// A4 is the reference tuning in Hz. Zero selects 440. An instrument tuned
	// off standard -- a piano at 442, a recording at 432 -- is analyzed
	// against what it is tuned to, not against what it should be.
	A4 float64

	// MinHz and MaxHz bound the frequencies folded into the classes. Zero
	// selects 27.5 (A0, the lowest piano key) and half the sample rate. Below
	// MinHz a bin is wider than the interval it is trying to resolve, and DC
	// carries the signal's offset rather than any pitch; above MaxHz there is
	// usually nothing musical left.
	MinHz, MaxHz float64

	// Norm is the per-frame normalization. Zero selects ChromaNormNone.
	Norm ChromaNorm
}

// ChromaNames labels the twelve pitch classes in the order every chroma frame
// holds them: C first, B last.
var ChromaNames = [12]string{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}

// Chroma is the energy of the twelve pitch classes against time.
//
// A linear spectrum scatters one note across the Hz axis as it moves between
// octaves; a chroma folds every octave together, so a passage and its
// transposition up an octave produce the same row. Frames[t][pc] is the energy
// of pitch class pc in the frame starting at Times[t], with pc running C
// through B in the order of ChromaNames.
type Chroma struct {
	Frames [][]float64 // Frames[t][pc]
	Times  []float64   // start of each frame in seconds

	Rate         float64
	A4           float64
	MinHz, MaxHz float64
	Norm         ChromaNorm
}

// PeakClass returns the pitch class holding the most energy in frame t, in
// the same C-through-B numbering as ChromaNames. It is -1 for an all-zero
// frame, which is what silence folds to.
func (c *Chroma) PeakClass(t int) int {
	if t < 0 || t >= len(c.Frames) {
		return -1
	}
	best := -1
	for pc, v := range c.Frames[t] {
		if best < 0 || v > c.Frames[t][best] {
			best = pc
		}
	}
	if best >= 0 && c.Frames[t][best] == 0 {
		return -1
	}
	return best
}

// PitchClass returns the pitch class a frequency belongs to under the given
// reference tuning, in the C-through-B numbering of ChromaNames. It is the
// nearest class: a frequency between two of them belongs to the closer one.
// A non-positive frequency has no class and returns -1.
func PitchClass(hz, a4 float64) int {
	if hz <= 0 || a4 <= 0 {
		return -1
	}
	midi := 69 + 12*math.Log2(hz/a4)
	k := int(math.Round(midi))
	return ((k % 12) + 12) % 12
}

// chromaBin is one spectral bin's contribution to the pitch classes: the two
// classes its frequency falls between and the weight each gets.
type chromaBin struct {
	pc0, pc1 int
	w0, w1   float64
	on       bool
}

// chromaBins assigns every frequency its pair of pitch classes and weights.
//
// A bin rarely sits exactly on a semitone center, and a hard assignment would
// jump class the moment a tone drifts a quarter semitone -- which is precisely
// what a detuned instrument does. Instead the bin's energy is split between
// the two semitone centers bracketing it with a raised cosine: at the center
// one class gets everything, at the midpoint each gets half, and the weights
// always sum to one, so folding conserves energy and a tone a quarter tone
// sharp still peaks in its own class. The same split absorbs the leakage a
// window leaves on the bins beside a tone.
func chromaBins(freqs []float64, a4, minHz, maxHz float64) []chromaBin {
	bins := make([]chromaBin, len(freqs))
	for i, f := range freqs {
		if f < minHz || f > maxHz || f <= 0 {
			continue
		}
		midi := 69 + 12*math.Log2(f/a4)
		lo := math.Floor(midi)
		frac := midi - lo
		s := math.Sin(math.Pi / 2 * frac)
		c := math.Cos(math.Pi / 2 * frac)
		pc := func(k float64) int {
			ki := int(k)
			return ((ki % 12) + 12) % 12
		}
		bins[i] = chromaBin{
			pc0: pc(lo), pc1: pc(lo + 1),
			w0: c * c, w1: s * s,
			on: true,
		}
	}
	return bins
}

// foldChroma adds one frame's per-bin powers into the classes.
func foldChroma(dst *[12]float64, bins []chromaBin, power []float64) {
	for i, b := range bins {
		if !b.on {
			continue
		}
		p := power[i]
		dst[b.pc0] += p * b.w0
		dst[b.pc1] += p * b.w1
	}
}

// normChroma applies the per-frame normalization in place. A silent frame
// divides by zero under either scaling, and stays all zero instead.
func normChroma(row []float64, norm ChromaNorm) {
	switch norm {
	case ChromaNormSum:
		var sum float64
		for _, v := range row {
			sum += v
		}
		if sum == 0 {
			return
		}
		for i := range row {
			row[i] /= sum
		}
	case ChromaNormMax:
		peak := 0.0
		for _, v := range row {
			peak = math.Max(peak, v)
		}
		if peak == 0 {
			return
		}
		for i := range row {
			row[i] /= peak
		}
	}
}

// ChromaBuilder computes a Chroma from a mono signal handed over a piece at a
// time. Each frame is folded into the classes on arrival, so nothing
// proportional to the input length is held beyond the frames themselves. It
// is not safe for concurrent use.
type ChromaBuilder struct {
	rate         float64
	opt          ChromaOptions
	size, hop    int
	a4, min, max float64
	w            []float64
	gain         float64
	fft          *dsp.FFT[complex128]
	spec         []complex128
	buf          []float64
	ring         []float64
	have         int
	drop         int64
	start        int64
	total        int64
	bins         []chromaBin
	power        []float64
	frames       [][]float64
	times        []float64
	err          error
}

// NewChromaBuilder starts a chroma analysis.
func NewChromaBuilder(rate float64, opt ChromaOptions) (*ChromaBuilder, error) {
	if rate <= 0 {
		return nil, fmt.Errorf("analysis: a sample rate of %g", rate)
	}
	if opt.Size == 1 {
		return nil, fmt.Errorf("analysis: a frame size of %d; two is the smallest transform with a frequency axis", opt.Size)
	}
	size := roundPow2(opt.Size, 2048)
	hop := opt.Hop
	if hop <= 0 {
		hop = size / 4
	}
	if hop <= 0 {
		hop = 1
	}
	a4 := opt.A4
	if a4 == 0 {
		a4 = 440
	}
	if a4 < 0 {
		return nil, fmt.Errorf("analysis: a reference tuning of %g Hz", a4)
	}
	minHz, maxHz := opt.MinHz, opt.MaxHz
	if minHz <= 0 {
		minHz = 27.5
	}
	if maxHz <= 0 {
		maxHz = rate / 2
	}
	if minHz >= maxHz {
		return nil, fmt.Errorf("analysis: an empty frequency range %g to %g Hz", minHz, maxHz)
	}
	if opt.Norm < ChromaNormNone || opt.Norm > ChromaNormMax {
		return nil, fmt.Errorf("analysis: a normalization of %d", opt.Norm)
	}

	b := &ChromaBuilder{
		rate: rate, opt: opt, size: size, hop: hop,
		a4: a4, min: minHz, max: maxHz,
	}
	b.w = make([]float64, size)
	if opt.Window != nil {
		opt.Window(b.w)
	} else {
		dsp.KaiserWindow(b.w, analysisBeta)
	}
	b.gain, _ = dsp.WindowGain(b.w)

	f, err := dsp.NewFFT[complex128](size)
	if err != nil {
		return nil, err
	}
	b.fft = f
	b.spec = make([]complex128, size)
	b.buf = make([]float64, size)
	b.ring = make([]float64, size)

	half := size/2 + 1
	freqs := make([]float64, half)
	for i := range freqs {
		freqs[i] = float64(i) * rate / float64(size)
	}
	b.bins = chromaBins(freqs, b.a4, b.min, b.max)
	b.power = make([]float64, half)
	return b, nil
}

// Reset clears the accumulated frames, so the builder starts a new signal.
func (b *ChromaBuilder) Reset() {
	// The options were validated when this builder was made.
	n, err := NewChromaBuilder(b.rate, b.opt)
	if err != nil {
		return
	}
	*b = *n
}

// Write adds samples.
func (b *ChromaBuilder) Write(x []float64) error {
	if b.err != nil {
		return b.err
	}
	b.total += int64(len(x))
	for len(x) > 0 {
		if b.drop > 0 {
			n := min(b.drop, int64(len(x)))
			x = x[n:]
			b.drop -= n
			continue
		}
		n := copy(b.ring[b.have:b.size], x)
		b.have += n
		x = x[n:]
		if b.have < b.size {
			return nil
		}
		b.emit()
		b.advance()
	}
	return nil
}

// advance slides the ring on by one hop, the same scheme SpectrogramBuilder
// uses: a hop wider than the frame drops the samples no frame covers.
func (b *ChromaBuilder) advance() {
	b.start += int64(b.hop)
	if b.hop < b.have {
		copy(b.ring, b.ring[b.hop:b.have])
		b.have -= b.hop
		return
	}
	b.drop = int64(b.hop - b.have)
	b.have = 0
}

// emit transforms the frame in the ring and folds it into the classes.
//
// The magnitude arithmetic matches the spectrogram's exactly -- window,
// transform, scale by the window's gain and by the mirror bin's two, DC and
// Nyquist halved -- so a chroma and a spectrogram of the same signal disagree
// about nothing but the folding. The class energies are powers, not
// magnitudes: energy is what adds across octaves.
func (b *ChromaBuilder) emit() {
	for i := range b.size {
		b.buf[i] = b.ring[i] * b.w[i]
	}
	b.fft.ForwardReal(b.spec, b.buf)
	for i := range b.power {
		m := 2 * cmplx.Abs(b.spec[i]) / b.gain
		if i == 0 || i == b.size/2 {
			m /= 2
		}
		b.power[i] = m * m
	}
	var row [12]float64
	foldChroma(&row, b.bins, b.power)
	out := make([]float64, 12)
	copy(out, row[:])
	normChroma(out, b.opt.Norm)
	b.frames = append(b.frames, out)
	b.times = append(b.times, float64(b.start)/b.rate)
}

// Close finishes the analysis. The builder must not be written to again.
//
// A partial frame at the tail is dropped rather than zero-padded: padding
// would report the tail's energy against a window mostly covering silence,
// and a chord fading out would read as a different chord. This is the same
// choice the spectrogram makes.
func (b *ChromaBuilder) Close() (*Chroma, error) {
	if b.err != nil {
		return nil, b.err
	}
	if len(b.frames) == 0 {
		b.err = fmt.Errorf("analysis: %d samples is fewer than one %d point frame", b.total, b.size)
		return nil, b.err
	}
	return &Chroma{
		Frames: b.frames,
		Times:  b.times,
		Rate:   b.rate,
		A4:     b.a4,
		MinHz:  b.min,
		MaxHz:  b.max,
		Norm:   b.opt.Norm,
	}, nil
}

// ChromaOf cuts x into overlapping frames and folds each into the pitch
// classes.
//
// It is the whole-signal form of ChromaBuilder and produces exactly what
// feeding the same samples to a builder in any number of pieces produces.
func ChromaOf(x []float64, rate float64, opt ChromaOptions) (*Chroma, error) {
	b, err := NewChromaBuilder(rate, opt)
	if err != nil {
		return nil, err
	}
	if err := b.Write(x); err != nil {
		return nil, err
	}
	return b.Close()
}

// ChromaFromFrames folds existing spectral frames into the pitch classes, one
// chroma frame per spectrum. freqs is each bin's frequency in Hz and frames
// are linear magnitudes, which are squared into the energies the classes
// accumulate. The input frames are read, never written.
//
// It is the way to get a chroma from a spectrum computed elsewhere -- a
// filter bank, a constant-Q transform -- without re-transforming the signal.
// Times is carried through for labeling; pass nil if the frames have none.
func ChromaFromFrames(freqs []float64, frames [][]float64, times []float64, opt ChromaOptions) (*Chroma, error) {
	if len(freqs) == 0 {
		return nil, errors.New("analysis: no frequency axis")
	}
	a4 := opt.A4
	if a4 == 0 {
		a4 = 440
	}
	if a4 < 0 {
		return nil, fmt.Errorf("analysis: a reference tuning of %g Hz", a4)
	}
	minHz, maxHz := opt.MinHz, opt.MaxHz
	if minHz <= 0 {
		minHz = 27.5
	}
	if maxHz <= 0 {
		maxHz = freqs[len(freqs)-1]
	}
	if minHz >= maxHz {
		return nil, fmt.Errorf("analysis: an empty frequency range %g to %g Hz", minHz, maxHz)
	}
	if opt.Norm < ChromaNormNone || opt.Norm > ChromaNormMax {
		return nil, fmt.Errorf("analysis: a normalization of %d", opt.Norm)
	}
	if times != nil && len(times) != len(frames) {
		return nil, fmt.Errorf("analysis: %d times for %d frames", len(times), len(frames))
	}
	if len(frames) == 0 {
		return nil, errors.New("analysis: no frames")
	}

	bins := chromaBins(freqs, a4, minHz, maxHz)
	power := make([]float64, len(freqs))
	out := make([][]float64, len(frames))
	for t, frame := range frames {
		if len(frame) != len(freqs) {
			return nil, fmt.Errorf("analysis: frame %d has %d bins against a frequency axis of %d", t, len(frame), len(freqs))
		}
		for i, m := range frame {
			power[i] = m * m
		}
		var row [12]float64
		foldChroma(&row, bins, power)
		r := make([]float64, 12)
		copy(r, row[:])
		normChroma(r, opt.Norm)
		out[t] = r
	}
	return &Chroma{
		Frames: out,
		Times:  times,
		A4:     a4,
		MinHz:  minHz,
		MaxHz:  maxHz,
		Norm:   opt.Norm,
	}, nil
}
