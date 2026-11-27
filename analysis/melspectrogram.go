package analysis

import (
	"fmt"
	"math"
	"math/cmplx"

	"samuelks.com/dsp"
)

// MelOptions describes a log-mel spectrogram: the STFT that feeds it and the
// mel filter bank that folds each power spectrum down to a few auditory
// bands. The STFT fields mean what they mean in STFTOptions.
type MelOptions struct {
	// Size is the transform length, rounded up to a power of two. Zero selects
	// 2048. Size it for the recording with FrameSize, as for a Spectrogram.
	Size int

	// Hop between frames. Zero selects Size/4.
	Hop int

	// Window is applied to each frame. Nil selects the analysis Kaiser.
	Window func([]float64)

	// Bands is the number of mel bands each frame is folded into. Zero
	// selects 40.
	Bands int

	// MinFreq and MaxFreq bound the filter bank in Hz; the band centers are
	// spaced evenly in mel between them. Zero selects 0 and half the sample
	// rate. A maximum above the Nyquist frequency, a negative minimum, or a
	// range that is empty is an error, as is a band count so high for the
	// transform length that some band has no frequency bin to gather.
	MinFreq float64
	MaxFreq float64

	// FloorDB clips each band's log energy from below, which is where silence
	// lands. Zero selects -180.
	FloorDB float64
}

// MelSpectrogram is a log-mel energy per time step: the linear spectrum
// compressed onto the auditory mel scale, in dB.
type MelSpectrogram struct {
	Frames [][]float64 // Frames[t][band]

	// Times is the start of each frame in seconds.
	Times []float64

	// Mels is the center frequency of each band in Hz. The bands are evenly
	// spaced on the mel scale, so these are not.
	Mels []float64

	Rate  float64
	Floor float64
	Peak  float64
}

// melOf and hzOfMel convert between Hz and the mel scale, where equal
// intervals sound equally far apart. The scale is the HTK one,
// 2595*log10(1+f/700): linear below about a kilohertz and logarithmic above,
// so a kilohertz is a thousand mel.
func melOf(hz float64) float64    { return 2595 * math.Log10(1+hz/700) }
func hzOfMel(mel float64) float64 { return 700 * (math.Pow(10, mel/2595) - 1) }

// MelSpectrogramOf cuts x into frames and folds each into mel bands.
//
// It is the whole-signal form of MelSpectrogramBuilder and produces exactly
// what feeding the same samples to a builder in any number of pieces
// produces.
func MelSpectrogramOf(x []float64, rate float64, opt MelOptions) (*MelSpectrogram, error) {
	b, err := NewMelSpectrogramBuilder(rate, opt)
	if err != nil {
		return nil, err
	}
	if err := b.Write(x); err != nil {
		return nil, err
	}
	return b.Close()
}

// MelSpectrogramBuilder computes a log-mel spectrogram from signal fed a
// piece at a time. Each frame is transformed and folded into its bands on
// arrival, so nothing proportional to the input length is ever held. It is
// not safe for concurrent use.
type MelSpectrogramBuilder struct {
	rate  float64
	opt   MelOptions
	size  int
	hop   int
	floor float64

	w    []float64
	gain float64

	fft  *dsp.FFT[complex128]
	spec []complex128
	rbuf []float64

	ring []float64
	have int
	drop int64

	start int64
	total int64

	mels    []float64
	filters []melFilter
	frames  [][]float64
	times   []float64
	peak    float64
	err     error
}

// melFilter is one triangular band of the mel filter bank, stored sparsely:
// the bins of the power spectrum it gathers and the weight on each.
type melFilter struct {
	lo int
	w  []float64
}

// NewMelSpectrogramBuilder starts a log-mel spectrogram.
func NewMelSpectrogramBuilder(rate float64, opt MelOptions) (*MelSpectrogramBuilder, error) {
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
	bands := opt.Bands
	if bands == 0 {
		bands = 40
	}
	if bands < 0 {
		return nil, fmt.Errorf("analysis: %d mel bands", opt.Bands)
	}
	minF, maxF := opt.MinFreq, opt.MaxFreq
	if maxF == 0 {
		maxF = rate / 2
	}
	if minF < 0 {
		return nil, fmt.Errorf("analysis: a minimum frequency of %g Hz", minF)
	}
	if maxF > rate/2 {
		return nil, fmt.Errorf("analysis: a maximum frequency of %g Hz at a sample rate of %g", maxF, rate)
	}
	if minF >= maxF {
		return nil, fmt.Errorf("analysis: an empty frequency range %g to %g Hz", minF, maxF)
	}

	b := &MelSpectrogramBuilder{
		rate: rate, opt: opt, size: size, hop: hop,
		floor: floorOr(opt.FloorDB, -180),
		peak:  math.Inf(-1),
		ring:  make([]float64, size),
		rbuf:  make([]float64, size),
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

	if err := b.filterBank(bands, minF, maxF); err != nil {
		return nil, err
	}
	return b, nil
}

// filterBank lays out bands triangular filters, their vertices the
// frequencies that are evenly spaced in mel between minF and maxF, and keeps
// each as the bins it gathers with a nonzero weight. A band with no bin
// inside its triangle gathers nothing, which is a band count the transform
// length cannot resolve, and is an error rather than a row of floor.
func (b *MelSpectrogramBuilder) filterBank(bands int, minF, maxF float64) error {
	vertex := make([]float64, bands+2)
	mlo, mhi := melOf(minF), melOf(maxF)
	for i := range vertex {
		vertex[i] = hzOfMel(mlo + float64(i)*(mhi-mlo)/float64(bands+1))
	}
	bins := b.size/2 + 1
	df := b.rate / float64(b.size)
	b.mels = make([]float64, bands)
	b.filters = make([]melFilter, bands)
	for band := 0; band < bands; band++ {
		a, c, z := vertex[band], vertex[band+1], vertex[band+2]
		b.mels[band] = c
		var f melFilter
		f.lo = -1
		for k := 0; k < bins; k++ {
			fk := float64(k) * df
			var w float64
			switch {
			case fk <= a || fk >= z:
			case fk <= c:
				w = (fk - a) / (c - a)
			default:
				w = (z - fk) / (z - c)
			}
			if w == 0 {
				continue
			}
			if f.lo < 0 {
				f.lo = k
			}
			for f.lo+len(f.w) < k {
				f.w = append(f.w, 0)
			}
			f.w = append(f.w, w)
		}
		if f.lo < 0 {
			return fmt.Errorf("analysis: mel band %d of %d spans %g to %g Hz, which no %d point transform bin falls inside; fewer bands or a longer frame", band, bands, a, z, b.size)
		}
		b.filters[band] = f
	}
	return nil
}

// Write adds real samples.
func (b *MelSpectrogramBuilder) Write(x []float64) error {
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

// advance slides the ring on by one hop, as SpectrogramBuilder.advance does.
func (b *MelSpectrogramBuilder) advance() {
	b.start += int64(b.hop)
	if b.hop < b.have {
		copy(b.ring, b.ring[b.hop:b.have])
		b.have -= b.hop
		return
	}
	b.drop = int64(b.hop - b.have)
	b.have = 0
}

// emit transforms the frame in the ring and folds its power spectrum into
// the mel bands.
//
// The spectrum is scaled as SpectrogramBuilder.emitReal scales it, so a
// full-scale sine sums to 0 dB in the bands its energy falls in. Each band
// gathers linear power -- decibels must never be summed -- and only the
// band's total is turned into decibels, floored from below, which is where a
// silent band lands.
func (b *MelSpectrogramBuilder) emit() {
	for i := range b.size {
		b.rbuf[i] = b.ring[i] * b.w[i]
	}
	b.fft.ForwardReal(b.spec, b.rbuf)

	row := make([]float64, len(b.filters))
	for band, f := range b.filters {
		var e float64
		for j, w := range f.w {
			k := f.lo + j
			m := 2 * cmplx.Abs(b.spec[k]) / b.gain
			if k == 0 || k == b.size/2 {
				m /= 2
			}
			e += w * m * m
		}
		db := dbPower(e)
		if db < b.floor || math.IsNaN(db) {
			db = b.floor
		}
		b.peak = math.Max(b.peak, db)
		row[band] = db
	}
	b.frames = append(b.frames, row)
	b.times = append(b.times, float64(b.start)/b.rate)
}

// Reset clears the accumulated frames, so the builder starts a new signal.
func (b *MelSpectrogramBuilder) Reset() {
	// The options were validated when this builder was made.
	n, err := NewMelSpectrogramBuilder(b.rate, b.opt)
	if err != nil {
		return
	}
	*b = *n
}

// Close finishes the spectrogram. The builder must not be written to again.
func (b *MelSpectrogramBuilder) Close() (*MelSpectrogram, error) {
	if b.err != nil {
		return nil, b.err
	}
	if len(b.frames) == 0 {
		b.err = fmt.Errorf("analysis: %d samples is fewer than one %d point frame", b.total, b.size)
		return nil, b.err
	}
	peak := b.peak
	if math.IsInf(peak, -1) {
		peak = 0
	}
	return &MelSpectrogram{
		Frames: b.frames,
		Times:  b.times,
		Mels:   b.mels,
		Rate:   b.rate,
		Floor:  b.floor,
		Peak:   peak,
	}, nil
}
