package sampleio

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"samuelks.com/dsp"
)

// downmixFrames is how many frames a Downmix reads at a time: enough that a
// read and a decode are not paid per stereo sample, small enough that the
// scratch planes stay in cache.
const downmixFrames = 4096

// halfSqrt2 is 1/sqrt(2), the -3.01 dB a center or surround channel gets in
// the usual stereo fold. It is written as math.Sqrt2/2 so that it is exactly
// half the constant, without a division that would round again.
const halfSqrt2 = math.Sqrt2 / 2

// StereoGains holds the coefficients a Downmix applies to each kind of
// speaker. With the speakers of one frame named FL, FR, FC, LFE, BL, BR, SL,
// SR and BC for front left, front right, front center, low frequency, back
// left, back right, side left, side right and back center, the fold is
//
//	L = Front*FL + Center*FC + LFE*LFE + Surround*(BL + SL + BC)
//	R = Front*FR + Center*FC + LFE*LFE + Surround*(BR + SR + BC)
//
// A front left-of-center speaker uses Front into the left output, and a right
// of-center one into the right. A gain may be negative, which subtracts a
// channel, or larger than one, though the fold is then more likely to pass
// full scale.
type StereoGains struct {
	// Front is the gain of a front left or front right speaker, into the
	// output on its own side. One keeps a stereo stream unchanged.
	Front float64

	// Center is the gain of a front center speaker into both outputs.
	Center float64

	// Surround is the gain of a back or side speaker into the output on its
	// own side. It is also the gain of a back center speaker into both.
	Surround float64

	// LFE is the gain of the low-frequency channel into both outputs. Zero,
	// the default, leaves the band-limited effects out of the fold.
	LFE float64
}

// DefaultStereoGains is the usual fold: the front speakers at unity, the
// center and surrounds at -3.01 dB so that a mix of them keeps some of the
// headroom the front pair leaves, and the LFE channel left out.
var DefaultStereoGains = StereoGains{Front: 1, Center: halfSqrt2, Surround: halfSqrt2}

// check returns an error when a gain is not a finite number, which would
// silently poison every frame it touched.
func (g StereoGains) check() error {
	for _, c := range []struct {
		name string
		gain float64
	}{
		{"front", g.Front},
		{"center", g.Center},
		{"surround", g.Surround},
		{"LFE", g.LFE},
	} {
		if math.IsNaN(c.gain) || math.IsInf(c.gain, 0) {
			return fmt.Errorf("sampleio: the %s gain is %v", c.name, c.gain)
		}
	}
	return nil
}

// gainsFor returns the gain of one speaker into the left and right outputs.
// A speaker with no stereo place, or none at all, gets nothing.
func (g StereoGains) gainsFor(sp uint32) (left, right float64) {
	switch sp {
	case SpeakerFrontLeft, SpeakerFrontLeftOfCenter:
		return g.Front, 0
	case SpeakerFrontRight, SpeakerFrontRightOfCenter:
		return 0, g.Front
	case SpeakerFrontCenter:
		return g.Center, g.Center
	case SpeakerLowFrequency:
		return g.LFE, g.LFE
	case SpeakerBackLeft, SpeakerSideLeft:
		return g.Surround, 0
	case SpeakerBackRight, SpeakerSideRight:
		return 0, g.Surround
	case SpeakerBackCenter:
		return g.Surround, g.Surround
	}
	return 0, 0
}

// foldableSpeaker reports whether a speaker has a place in a stereo fold. LFE
// does even at its default gain of zero: the caller can give it a gain.
func foldableSpeaker(sp uint32) bool {
	switch sp {
	case SpeakerFrontLeft, SpeakerFrontRight, SpeakerFrontCenter, SpeakerLowFrequency,
		SpeakerBackLeft, SpeakerBackRight,
		SpeakerFrontLeftOfCenter, SpeakerFrontRightOfCenter,
		SpeakerBackCenter, SpeakerSideLeft, SpeakerSideRight:
		return true
	}
	return false
}

// validSpeaker reports whether sp names at most one speaker. Zero leaves a
// channel out, and one bit, known or not, names one speaker; a value with two
// or more bits set is a mistake in the caller's list rather than a channel.
// A single bit this package does not know is a speaker with no stereo place,
// as a height speaker is, so it is left out rather than refused.
func validSpeaker(sp uint32) bool {
	return sp == 0 || sp&(sp-1) == 0
}

// speakerName returns a short name for a speaker bit, for a note.
func speakerName(sp uint32) string {
	switch sp {
	case 0:
		return "not assigned to a speaker"
	case SpeakerFrontLeft:
		return "the front left speaker"
	case SpeakerFrontRight:
		return "the front right speaker"
	case SpeakerFrontCenter:
		return "the front center speaker"
	case SpeakerLowFrequency:
		return "the low-frequency speaker"
	case SpeakerBackLeft:
		return "the back left speaker"
	case SpeakerBackRight:
		return "the back right speaker"
	case SpeakerFrontLeftOfCenter:
		return "the front left-of-center speaker"
	case SpeakerFrontRightOfCenter:
		return "the front right-of-center speaker"
	case SpeakerBackCenter:
		return "the back center speaker"
	case SpeakerSideLeft:
		return "the side left speaker"
	case SpeakerSideRight:
		return "the side right speaker"
	case SpeakerTopCenter:
		return "the top center speaker"
	case SpeakerTopFrontLeft:
		return "the top front left speaker"
	case SpeakerTopFrontCenter:
		return "the top front center speaker"
	case SpeakerTopFrontRight:
		return "the top front right speaker"
	case SpeakerTopBackLeft:
		return "the top back left speaker"
	case SpeakerTopBackCenter:
		return "the top back center speaker"
	case SpeakerTopBackRight:
		return "the top back right speaker"
	}
	return fmt.Sprintf("speaker bit %#x", sp)
}

// FoldStereo folds one block of a multichannel stream into left and right and
// returns how many frames it wrote: the number of whole frames that left,
// right and every plane hold. planes holds one slice per channel, in file
// order, and speakers gives the speaker of each, one Speaker constant per
// plane or zero to leave that channel out. The channel order is the order of
// the planes, never the order of the bits in a mask.
//
// The fold of a frame depends only on that frame, so folding a stream in
// blocks of any size gives the same result as folding it in one call. It sums
// in float64 and narrows once, at width T, which is float32 or float64.
//
// It is linear and does not clip, so a fold of full-scale channels can pass
// full scale. A channel whose speaker has no stereo place, such as a height
// channel, contributes nothing, and so does one whose speaker gets a zero gain
// on every side. A frame whose channels all contribute nothing folds to
// silence. A speaker list with no channel that has a stereo place at all is an
// error, since that is a mistake rather than a quiet passage.
//
// FoldStereo allocates its sums on every call; a Reader that folds a stream a
// block at a time should use a Downmix, which keeps them.
func FoldStereo[T dsp.Float](left, right []T, planes [][]T, speakers []uint32, g StereoGains) (int, error) {
	gl, gr, err := foldGains[T](planes, speakers, g)
	if err != nil {
		return 0, err
	}
	frames := len(left)
	frames = min(frames, len(right))
	for _, p := range planes {
		frames = min(frames, len(p))
	}
	if frames <= 0 {
		return 0, nil
	}
	sumL, sumR := make([]float64, frames), make([]float64, frames)
	foldSums(planes, gl, gr, frames, sumL, sumR)
	for i := range frames {
		left[i], right[i] = T(sumL[i]), T(sumR[i])
	}
	return frames, nil
}

// foldGains returns the gain of each plane into each output. It checks that
// the speaker list matches the planes, that each entry names at most one
// speaker, and that at least one channel has a place in a stereo fold; a list
// of nothing but height speakers, say, cannot produce stereo at any gain.
func foldGains[T dsp.Float](planes [][]T, speakers []uint32, g StereoGains) (gl, gr []float64, err error) {
	if len(planes) != len(speakers) {
		return nil, nil, fmt.Errorf("sampleio: %d speakers for %d planes", len(speakers), len(planes))
	}
	if err := g.check(); err != nil {
		return nil, nil, err
	}
	gl = make([]float64, len(planes))
	gr = make([]float64, len(planes))
	place := false
	for c, sp := range speakers {
		if !validSpeaker(sp) {
			return nil, nil, fmt.Errorf("sampleio: speaker %#x for channel %d is not one speaker bit", sp, c)
		}
		gl[c], gr[c] = g.gainsFor(sp)
		if foldableSpeaker(sp) {
			place = true
		}
	}
	if !place {
		return nil, nil, errors.New("sampleio: no channel has a place in a stereo fold")
	}
	return gl, gr, nil
}

// foldSums accumulates the first frames of planes into sumL and sumR, which
// must hold frames zeros.
func foldSums[T dsp.Float](planes [][]T, gl, gr []float64, frames int, sumL, sumR []float64) {
	for c, p := range planes {
		if gl[c] != 0 {
			for i, v := range p[:frames] {
				sumL[i] += gl[c] * float64(v)
			}
		}
		if gr[c] != 0 {
			for i, v := range p[:frames] {
				sumR[i] += gr[c] * float64(v)
			}
		}
	}
}

// DownmixOptions configures a Downmix.
type DownmixOptions struct {
	// Gains sets the coefficient of each kind of speaker. Nil selects
	// DefaultStereoGains. The struct is taken as it is, so a caller that
	// changes one gain starts from a copy of DefaultStereoGains and changes
	// that, rather than leaving the rest zero.
	Gains *StereoGains

	// Speakers gives the speaker of each channel, in file order, one of the
	// Speaker constants or zero to leave the channel out. It is required for a
	// stream of more than two channels whose Layout.ChannelMask is zero, and
	// is otherwise optional. When it is given, it replaces the stream's mask,
	// which lets a caller correct a wrong header; a Note records that the mask
	// was ignored.
	//
	// A channel may name the same speaker as another: both then contribute.
	// The mask a WAV stores cannot do that, but a caller folding two sources
	// may want to.
	Speakers []uint32
}

// Downmix folds a multichannel stream into a left and right pair, one block at
// a time, for a listener with two speakers. It reads through ReadPlanar, so
// the stream is consumed in blocks and nothing proportional to its length is
// held.
//
// A stream with a WAV speaker mask is folded by it: front left and right go to
// their own outputs, front center to both, back and side speakers to the
// output on their side, back center to both, and the low-frequency channel to
// both at the default gain of zero, which leaves it out. A channel whose
// speaker has no place in a stereo pair, such as a height channel, is left out
// and named in Notes. StereoGains sets the gain of each kind.
//
// A stream of one or two channels with no mask is taken as mono or stereo, the
// usual masks for those counts. A stream of more than two channels with no
// mask is refused rather than guessed at: DownmixOptions.Speakers gives the
// speaker of each channel in file order.
//
// The fold of a frame depends only on that frame, so any block size gives the
// same stereo stream, and Skip or SeekFrame may be used between reads. It is
// linear and does not clip: a fold of full-scale channels can pass full scale,
// which Notes reports the first time. A Writer clips such a sample when it
// encodes an integer format and records that in its own Info; a caller that
// wants to keep the headroom lowers the gains instead.
//
// It is not safe for concurrent use.
type Downmix struct {
	r        *Reader
	gains    StereoGains
	speakers []uint32

	// left and right are the gain of each channel into each output.
	left, right []float64

	notes     []string
	overrange bool

	planes     any // a read's planar scratch, a [][]T at the last width
	sumL, sumR []float64
}

// NewDownmix folds the stream r reads. The zero DownmixOptions takes
// DefaultStereoGains and the stream's speaker mask.
//
// r must be real: an I/Q stream's channels are one signal, not a speaker
// layout to fold.
func NewDownmix(r *Reader, opt DownmixOptions) (*Downmix, error) {
	if r == nil {
		return nil, errors.New("sampleio: a Downmix needs a Reader")
	}
	info := r.Info()
	if info.IQ {
		return nil, errors.New("sampleio: an I/Q stream is one signal, not a speaker layout to fold")
	}

	speakers, notes, err := downmixSpeakers(info, opt.Speakers)
	if err != nil {
		return nil, err
	}
	g := DefaultStereoGains
	if opt.Gains != nil {
		g = *opt.Gains
	}
	if err := g.check(); err != nil {
		return nil, err
	}

	d := &Downmix{
		r:        r,
		gains:    g,
		speakers: speakers,
		left:     make([]float64, len(speakers)),
		right:    make([]float64, len(speakers)),
		notes:    notes,
	}
	place := false
	for c, sp := range speakers {
		d.left[c], d.right[c] = g.gainsFor(sp)
		if foldableSpeaker(sp) {
			place = true
			continue
		}
		d.notes = append(d.notes, fmt.Sprintf(
			"channel %d is %s, which has no place in a stereo fold, so it is left out", c, speakerName(sp)))
	}
	if !place {
		return nil, fmt.Errorf("sampleio: none of the %d channels has a place in a stereo fold", len(speakers))
	}
	return d, nil
}

// downmixSpeakers returns the speaker of each channel and any note about how
// it was decided. An explicit list wins over the stream's mask.
func downmixSpeakers(info Info, explicit []uint32) ([]uint32, []string, error) {
	var notes []string
	if explicit != nil {
		if len(explicit) != info.Channels {
			return nil, nil, fmt.Errorf("sampleio: %d speakers for %d channels", len(explicit), info.Channels)
		}
		for c, sp := range explicit {
			if !validSpeaker(sp) {
				return nil, nil, fmt.Errorf("sampleio: speaker %#x for channel %d is not one speaker bit", sp, c)
			}
		}
		if info.ChannelMask != 0 {
			notes = append(notes, fmt.Sprintf(
				"the stream's speaker mask %#x was ignored in favor of the channel order given by Speakers",
				info.ChannelMask))
		}
		return slices.Clone(explicit), notes, nil
	}

	if info.ChannelMask == 0 {
		switch info.Channels {
		case 1:
			return []uint32{SpeakerFrontCenter}, nil, nil
		case 2:
			return []uint32{SpeakerFrontLeft, SpeakerFrontRight}, nil, nil
		}
		return nil, nil, fmt.Errorf(
			"sampleio: this stream has %d channels and no speaker mask; give their speakers in order with DownmixOptions.Speakers",
			info.Channels)
	}

	speakers := make([]uint32, 0, info.Channels)
	for sp := uint32(1); sp != 0; sp <<= 1 {
		if info.ChannelMask&sp != 0 {
			speakers = append(speakers, sp)
			if len(speakers) > info.Channels {
				break
			}
		}
	}
	if len(speakers) != info.Channels {
		return nil, nil, fmt.Errorf(
			"sampleio: the speaker mask %#x names %d speakers for %d channels",
			info.ChannelMask, len(speakers), info.Channels)
	}
	return speakers, nil, nil
}

// Info returns the Reader's description of the stream, including its speaker
// mask, even when an explicit Speakers list replaced that mask for the fold.
func (d *Downmix) Info() Info { return d.r.Info() }

// Speakers returns the speaker of each channel, in file order, that the fold
// uses. The caller may modify the slice.
func (d *Downmix) Speakers() []uint32 { return slices.Clone(d.speakers) }

// Gains returns the coefficients the fold applies.
func (d *Downmix) Gains() StereoGains { return d.gains }

// Notes lists what the fold has to say about the stream: a channel it leaves
// out, a mask it was told to ignore, and, once a read has produced one, a
// folded sample past full scale. The caller may modify the slice.
func (d *Downmix) Notes() []string {
	notes := slices.Clone(d.notes)
	if d.overrange {
		notes = append(notes, "a folded sample lies outside full scale; the fold does not clip, so an integer writer will")
	}
	return notes
}

// Skip moves the stream forward n frames, as Reader.Skip does. Nothing about
// the fold depends on the frames it passes over.
func (d *Downmix) Skip(n int64) (int64, error) { return d.r.Skip(n) }

// SeekFrame moves the stream so the next read starts at frame n, as
// Reader.SeekFrame does.
func (d *Downmix) SeekFrame(n int64) error { return d.r.SeekFrame(n) }

// Close closes the Reader, and the file Open opened for it.
func (d *Downmix) Close() error { return d.r.Close() }

// ReadStereo fills left and right with folded frames and returns how many
// frames it wrote. A frame goes to the same position in each, so both hold the
// same frames; a slice longer than the other waits, and the frames past the
// shorter one stay in the stream for the next read. It returns io.EOF only
// when it wrote none, as Reader.ReadPlanar does, and 0 and nil when either
// slice is empty.
//
// One call may take several reads, but the result is the same as folding the
// stream in any other block size. T is float32 or float64.
func (d *Downmix) ReadStereo[T dsp.Float](left, right []T) (int, error) {
	want := min(len(left), len(right))
	if want <= 0 {
		return 0, nil
	}
	planes := foldPlanes[T](&d.planes, len(d.speakers), min(want, downmixFrames))
	total := 0
	for total < want {
		head := planes
		if k := min(want-total, len(planes[0])); k < len(planes[0]) {
			head = make([][]T, len(planes))
			for c := range planes {
				head[c] = planes[c][:k]
			}
		}
		n, err := d.r.ReadPlanar(head)
		if n > 0 {
			if ferr := d.foldBlock(left[total:], right[total:], head, n); ferr != nil {
				return total, ferr
			}
			total += n
		}
		if err != nil {
			if total > 0 {
				return total, nil
			}
			return 0, err
		}
		if n == 0 {
			return total, nil
		}
	}
	return total, nil
}

// foldBlock folds the first n frames of planes into dstL and dstR.
func (d *Downmix) foldBlock[T dsp.Float](dstL, dstR []T, planes [][]T, n int) error {
	d.sumL = growFloats(d.sumL, n)
	d.sumR = growFloats(d.sumR, n)
	sumL, sumR := d.sumL[:n], d.sumR[:n]
	clear(sumL)
	clear(sumR)
	foldSums(planes, d.left, d.right, n, sumL, sumR)

	dstL, dstR = dstL[:n], dstR[:n]
	for i := range n {
		l, r := T(sumL[i]), T(sumR[i])
		dstL[i], dstR[i] = l, r
		if !d.overrange && (float64(l) > 1 || float64(l) < -1 || float64(r) > 1 || float64(r) < -1) {
			d.overrange = true
		}
	}
	return nil
}

// growFloats returns a []float64 of length n, reusing the capacity of s.
func growFloats(s []float64, n int) []float64 {
	if cap(s) < n {
		return make([]float64, n)
	}
	return s[:n]
}

// foldPlanes returns one scratch plane per channel, each frames long, kept in
// *slot so that repeated reads do not allocate. A read at another width
// replaces them.
func foldPlanes[T dsp.Float](slot *any, channels, frames int) [][]T {
	planes, _ := (*slot).([][]T)
	if cap(planes) < channels {
		planes = make([][]T, channels)
		*slot = planes
	}
	planes = planes[:channels]
	for c := range planes {
		if cap(planes[c]) < frames {
			planes[c] = make([]T, frames)
		}
		planes[c] = planes[c][:frames]
	}
	return planes
}
