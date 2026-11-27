package analysis

import (
	"errors"
	"fmt"
	"math"

	"samuelks.com/dsp"
)

// VoiceActivityOptions tunes a speech activity detector.
//
// The detector cuts a recording into overlapping frames and decides for each
// one whether it holds speech. It is sized for dialogue: a frame long enough to
// see the harmonic structure of a voice, a hop short enough to place a boundary,
// and durations in seconds so the same options work at any sample rate.
type VoiceActivityOptions struct {
	// FrameSec is the analysis frame length in seconds. Zero selects 20 ms,
	// which at 8 kHz is several harmonics of a low voice -- enough for a
	// spectrum that is obviously not noise.
	FrameSec float64

	// HopSec is how far the frame moves between decisions. Zero selects
	// FrameSec/2. It is rounded to a whole number of samples and is never more
	// than a frame, because a gap between frames would be a gap in the
	// analysis.
	HopSec float64

	// OnsetDB is how far a frame's mean square must rise above the tracked
	// background noise for speech to begin. Zero selects 6 dB.
	OnsetDB float64

	// ReleaseDB is how far it must fall before speech ends. Zero selects 3 dB.
	// It may not exceed OnsetDB: the lower release threshold is the hysteresis
	// that keeps a syllable's quieter tail from ending a segment.
	ReleaseDB float64

	// MaxFlatness is the largest spectral flatness a frame may have and still
	// be taken for speech. Zero selects 0.4. Flatness is the geometric mean of
	// the power spectrum over its arithmetic mean: near 1 for white noise and
	// near 0 for a voice, whose energy sits on a handful of harmonics. It is
	// what separates a noise burst from a syllable at the same level.
	MaxFlatness float64

	// MinSpeechSec is the shortest segment kept. Zero selects 100 ms. A click,
	// a door and the leading edge of a plosive are all shorter than a word.
	MinSpeechSec float64

	// MergeGapSec is the longest pause folded into the speech around it. Zero
	// selects 200 ms, which closes the gaps between the words of a phrase
	// without joining two phrases. Merging happens before MinSpeechSec is
	// applied, so a word split by a short pause still counts as one segment.
	MergeGapSec float64

	// NoiseSec is how much of the beginning is examined to seed the background
	// noise estimate. Zero selects 250 ms. The estimate starts at the quietest
	// frame of that stretch rather than its mean, so a recording that begins on
	// a syllable does not take the syllable as its floor.
	NoiseSec float64
}

// Segment is one span of speech as a half-open sample interval [Start, End).
//
// Samples, not seconds: an editor cuts samples, and converting from seconds
// here would round the boundary twice. Divide by VoiceActivity.Rate for a time.
type Segment struct {
	Start int64
	End   int64
}

// Samples returns the length of the segment in samples.
func (s Segment) Samples() int64 { return s.End - s.Start }

// VoiceActivity is the speech/silence segmentation of a recording.
type VoiceActivity struct {
	Rate    float64
	Samples int64

	// Segments are in order, disjoint and separated by a pause longer than the
	// merge gap. An all-silent recording has none.
	Segments []Segment
}

// SpeechSamples is the total length of the segments.
func (v *VoiceActivity) SpeechSamples() int64 {
	var n int64
	for _, s := range v.Segments {
		n += s.Samples()
	}
	return n
}

// SpeechSeconds is the total length of the segments in seconds.
func (v *VoiceActivity) SpeechSeconds() float64 {
	return float64(v.SpeechSamples()) / v.Rate
}

// VoiceActivityBuilder computes speech segments from a signal handed over a
// piece at a time.
//
// Each frame is reduced to two numbers as it arrives -- its mean-square level
// and its spectral flatness -- and only the positions of the segments are
// kept, so the builder holds a bounded amount of state however long the
// recording is. Its result does not depend on how the samples were divided
// into Write calls: a frame is never split across two calls, and the final
// partial frame is examined on Close.
type VoiceActivityBuilder struct {
	rate float64
	opt  VoiceActivityOptions

	frame, hop, nfft   int
	warm               int // frames of the opening used to seed the floor
	alpha              float64
	onsetDB, releaseDB float64
	maxFlat            float64
	minSpeech, gap     int64

	win  []float64
	fft  *dsp.FFT[complex128]
	spec []complex128

	ring     []float64
	have     int
	start    int64 // first sample of the next full frame
	analyzed int64 // one past the last sample of the last analyzed frame
	total    int64

	// The opening is held until the floor is chosen.
	warmFr []frameFeature

	noise  float64
	seeded bool

	active   bool
	segStart int64
	raw      []Segment
}

type frameFeature struct {
	start    int64
	power    float64 // mean square about the frame mean
	flatness float64 // geometric mean of the power spectrum over arithmetic mean
}

// minNoisePower is the smallest background the tracker can hold. It stands in
// for digital silence -- 1e-20 is -200 dBFS, far below any converter -- and
// keeps the comparison finite, so a recording of exact zeros does not turn every
// later sample into an infinite rise above the floor.
const minNoisePower = 1e-20

// noiseTau is the time constant, in seconds, with which the background noise
// estimate follows the signal outside speech. It is slow enough not to chase
// syllables and fast enough for a floor that drifts.
const noiseTau = 0.2

// minActivityFrame is the shortest frame worth transforming for a voice, in
// samples. At 8 kHz it is the default 20 ms frame exactly; below that a voice's
// harmonics cannot be told from noise at all and the decision becomes a coin
// toss on the flatness of a few bins. The hop is left alone, so a low sample
// rate costs overlap rather than time resolution.
const minActivityFrame = 160

// NewVoiceActivityBuilder starts a speech activity detector.
func NewVoiceActivityBuilder(rate float64, opt VoiceActivityOptions) (*VoiceActivityBuilder, error) {
	if rate <= 0 {
		return nil, fmt.Errorf("analysis: a sample rate of %g", rate)
	}

	frameSec := opt.FrameSec
	if frameSec <= 0 {
		frameSec = 0.02
	}
	frame := max(1, int(math.Round(frameSec*rate)))
	// A frame of a few dozen samples cannot resolve a harmonic spectrum at all:
	// at 2 kHz a 20 ms frame is 40 samples, and even a perfectly tonal voice
	// leaves the flatness wandering around the threshold, so a syllable is
	// reported as a train of fragments. Below that length the frame is
	// lengthened; the hop is not, so the decision stays time-resolved.
	frame = max(frame, minActivityFrame)

	hopSec := opt.HopSec
	if hopSec <= 0 {
		hopSec = frameSec / 2
	}
	hop := max(1, int(math.Round(hopSec*rate)))
	hop = min(hop, frame)

	on := opt.OnsetDB
	if on == 0 {
		on = 6
	}
	off := opt.ReleaseDB
	if off == 0 {
		off = 3
	}
	if off > on {
		return nil, fmt.Errorf("analysis: a release of %g dB above the onset of %g dB is not a hysteresis", off, on)
	}
	flat := opt.MaxFlatness
	if flat <= 0 {
		flat = 0.4
	}
	if flat > 1 {
		return nil, fmt.Errorf("analysis: a flatness threshold of %g, above the maximum of 1", flat)
	}
	minSpeechSec := opt.MinSpeechSec
	if minSpeechSec <= 0 {
		minSpeechSec = 0.1
	}
	gapSec := opt.MergeGapSec
	if gapSec <= 0 {
		gapSec = 0.2
	}
	noiseSec := opt.NoiseSec
	if noiseSec <= 0 {
		noiseSec = 0.25
	}

	b := &VoiceActivityBuilder{
		rate: rate, opt: opt,
		frame: frame, hop: hop,
		nfft:      max(64, roundPow2(frame, 256)),
		warm:      max(4, int(math.Ceil(noiseSec*rate/float64(hop)))),
		alpha:     1 - math.Exp(-float64(hop)/rate/noiseTau),
		onsetDB:   on,
		releaseDB: off,
		maxFlat:   flat,
		minSpeech: int64(math.Round(minSpeechSec * rate)),
		gap:       int64(math.Round(gapSec * rate)),
		ring:      make([]float64, frame),
		win:       make([]float64, frame),
		noise:     minNoisePower,
	}
	for i := range b.win {
		// Periodic Hann, which is the window a frame's own length calls for.
		// Leakage is not what decides a voice here: the flatness of a harmonic
		// spectrum is orders of magnitude away from noise either way.
		b.win[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(frame))
	}
	f, err := dsp.NewFFT[complex128](b.nfft)
	if err != nil {
		return nil, err
	}
	b.fft = f
	b.spec = make([]complex128, b.nfft)
	return b, nil
}

// Reset clears the accumulated state, so the builder starts a new signal.
func (b *VoiceActivityBuilder) Reset() {
	// The options were validated when this builder was made.
	n, err := NewVoiceActivityBuilder(b.rate, b.opt)
	if err != nil {
		return
	}
	*b = *n
}

// Write adds samples. Frames are formed across call boundaries, so where a
// Write ends has no effect on the result.
func (b *VoiceActivityBuilder) Write(x []float64) error {
	b.total += int64(len(x))
	for len(x) > 0 {
		n := copy(b.ring[b.have:b.frame], x)
		b.have += n
		x = x[n:]
		if b.have < b.frame {
			return nil
		}
		b.analyze(b.start, b.ring[:b.frame])
		b.analyzed = b.start + int64(b.frame)
		b.start += int64(b.hop)
		if b.hop < b.have {
			copy(b.ring, b.ring[b.hop:b.have])
			b.have -= b.hop
		} else {
			b.have = 0
		}
	}
	return nil
}

// analyze computes one frame's features, which is the only part that needs the
// samples. Everything after it is arithmetic on two numbers.
func (b *VoiceActivityBuilder) analyze(start int64, x []float64) {
	var sum float64
	for _, v := range x {
		sum += v
	}
	mean := sum / float64(len(x))

	var power float64
	for _, v := range x {
		d := v - mean
		power += d * d
	}
	power /= float64(len(x))

	// The window is matched to the length actually analyzed: the final partial
	// frame is shorter, and full-frame Hann coefficients applied to it would be
	// an arbitrary taper that changes with the tail length.
	for i, v := range x {
		w := 1.0
		if len(x) > 1 {
			if len(x) == b.frame {
				w = b.win[i]
			} else {
				w = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(len(x)))
			}
		}
		b.spec[i] = complex(w*(v-mean), 0)
	}
	for i := len(x); i < b.nfft; i++ {
		b.spec[i] = 0
	}
	b.fft.Forward(b.spec, b.spec)

	// DC and Nyquist say nothing about whether the frame is a voice, and a real
	// signal's second half repeats the first: bins 1 through nfft/2-1 are its
	// independent content.
	var sumP, sumLog float64
	bins := b.nfft/2 - 1
	for k := 1; k < b.nfft/2; k++ {
		re, im := real(b.spec[k]), imag(b.spec[k])
		p := re*re + im*im
		sumP += p
		// The epsilon lets a harmonic spectrum with empty bins have a finite
		// geometric mean. It is far below any power a converter can carry.
		sumLog += math.Log(p + 1e-300)
	}
	flatness := 1.0
	if bins > 0 && sumP > 0 {
		am := sumP / float64(bins)
		gm := math.Exp(sumLog / float64(bins))
		flatness = min(1, gm/am)
	}

	b.feature(frameFeature{start: start, power: power, flatness: flatness})
}

// feature feeds a frame to the detector. The opening is held until the floor
// can be seeded from it.
func (b *VoiceActivityBuilder) feature(f frameFeature) {
	if !b.seeded {
		b.warmFr = append(b.warmFr, f)
		if len(b.warmFr) >= b.warm {
			b.seed()
		}
		return
	}
	b.classify(f)
}

// seed fixes the initial background from the quietest frame of the opening, and
// judges the opening once against it.
//
// The minimum rather than the mean: a recording that begins on a syllable would
// otherwise take that syllable as its noise floor and hear nothing. The opening
// is judged after the floor is chosen, not while it was still moving, so that a
// syllable at the start is compared with the room tone behind it rather than
// with itself. While it is judged nothing may move the floor -- the warm frames
// above it are the sound the floor is meant to sit under.
func (b *VoiceActivityBuilder) seed() {
	floor := math.Inf(1)
	for _, f := range b.warmFr {
		floor = math.Min(floor, f.power)
	}
	if math.IsInf(floor, 1) {
		return
	}
	b.noise = math.Max(floor, minNoisePower)
	b.seeded = true
	warm := b.warmFr
	b.warmFr = nil
	for _, f := range warm {
		b.classify(f)
	}
}

// classify makes one frame's speech decision and updates the background.
//
// A frame is speech when it is both loud enough above the tracked noise and
// tonal enough to be a voice. Rising above OnsetDB opens a segment; the segment
// closes at the first frame that is either below ReleaseDB or noise-flat.
// Measuring against the background rather than against the last loud frame is
// what keeps the release from being dragged out by a decay: the background does
// not move while speech is present, so the comparison is with the silence
// before it.
//
// Outside a segment the background follows everything except a frame that could
// be the beginning of one. Learning from a frame in the hysteresis band that is
// still tonal would raise the floor against the very syllable it announces.
func (b *VoiceActivityBuilder) classify(f frameFeature) {
	ratioDB := math.Inf(-1)
	switch {
	case f.power > 0 && b.noise > 0:
		ratioDB = dbPower(f.power / b.noise)
	case f.power > 0:
		ratioDB = math.Inf(1)
	}
	voiced := f.flatness < b.maxFlat
	speech := voiced && ratioDB >= b.releaseDB

	if b.active {
		if speech {
			return
		}
		// End at the quiet frame's start. With a half-frame hop a frame that
		// straddles an abrupt end still carries enough energy to stay active, so
		// this lands at the boundary rather than a frame beyond it.
		b.raw = append(b.raw, Segment{Start: b.segStart, End: f.start})
		b.active = false
		b.segStart = 0
	}

	if !speech {
		b.track(f)
	}
	if voiced && ratioDB >= b.onsetDB {
		b.active = true
		b.segStart = f.start
	}
}

// track moves the background noise estimate towards a frame.
func (b *VoiceActivityBuilder) track(f frameFeature) {
	b.noise += b.alpha * (f.power - b.noise)
	b.noise = math.Max(b.noise, minNoisePower)
}

// Close finishes the segmentation. The samples after the last whole frame are
// analyzed as one partial frame if at least a hop of them remains; a shorter
// tail cannot move a boundary by more than that hop. A phrase still in progress
// is closed at the last sample, so the recording ends with speech rather than a
// hop of silence that was never in it.
//
// A signal with no samples is an error, as it is for every builder here; a
// signal too short to produce a frame is reported as having no segments rather
// than as a failure.
func (b *VoiceActivityBuilder) Close() (*VoiceActivity, error) {
	if b.total == 0 {
		return nil, errors.New("analysis: no samples")
	}

	if !b.seeded {
		b.seed()
	}
	if tail := int(b.total - b.analyzed); tail >= b.hop {
		off := int(b.analyzed - b.start)
		b.analyze(b.analyzed, b.ring[off:off+tail])
	}
	if b.active {
		b.raw = append(b.raw, Segment{Start: b.segStart, End: b.total})
		b.active = false
	}

	merged := mergeSegments(b.raw, b.gap)
	var kept []Segment
	for _, s := range merged {
		if s.Samples() >= b.minSpeech {
			kept = append(kept, s)
		}
	}
	return &VoiceActivity{Rate: b.rate, Samples: b.total, Segments: kept}, nil
}

// mergeSegments joins segments whose separating pause is not longer than gap,
// so that a pause and a gap of the same number of samples are one rule rather
// than two. Both inputs and the result are in order.
func mergeSegments(in []Segment, gap int64) []Segment {
	if len(in) < 2 {
		return in
	}
	out := make([]Segment, 0, len(in))
	cur := in[0]
	for _, s := range in[1:] {
		if s.Start-cur.End <= gap {
			cur.End = max(cur.End, s.End)
			continue
		}
		out = append(out, cur)
		cur = s
	}
	return append(out, cur)
}

// VoiceActivityOf is the whole-signal form.
func VoiceActivityOf(x []float64, rate float64, opt VoiceActivityOptions) (*VoiceActivity, error) {
	b, err := NewVoiceActivityBuilder(rate, opt)
	if err != nil {
		return nil, err
	}
	if err := b.Write(x); err != nil {
		return nil, err
	}
	return b.Close()
}
