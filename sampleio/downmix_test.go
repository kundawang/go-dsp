package sampleio

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"samuelks.com/dsp/pcm"
)

// The 5.1 fixture, sampleio/testdata/surround-51-i16le.wav, holds six frames,
// one impulse per frame on one channel, with a distinct level on each so a
// test can tell which channel went where:
//
//	frame 0: front left    at 0.5
//	frame 1: front right   at 0.25
//	frame 2: front center  at 0.125
//	frame 3: LFE           at 0.0625
//	frame 4: back left     at 0.03125
//	frame 5: back right    at 0.015625
//
// WAVE_FORMAT_EXTENSIBLE's 5.1 mask is FL|FR|FC|LFE|BL|BR, which is 0x3f, so
// the channel order is the order above. ffmpeg wrote it, which keeps the
// header out of this package's own hands.
const fixture51 = "surround-51-i16le.wav"

// fixture51Levels is the level of the impulse in each frame of the fixture,
// in channel order.
var fixture51Levels = []float64{0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625}

func open51(t *testing.T) *Reader {
	t.Helper()
	r, err := Open(filepath.Join("testdata", fixture51), Layout{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// readStereo drains a Downmix to the end in blocks of at most block frames.
func readStereo(t *testing.T, d *Downmix, block int) (left, right []float64) {
	t.Helper()
	l := make([]float64, block)
	r := make([]float64, block)
	for {
		n, err := d.ReadStereo(l, r)
		left = append(left, l[:n]...)
		right = append(right, r[:n]...)
		if errors.Is(err, io.EOF) {
			return left, right
		}
		if err != nil {
			t.Fatalf("ReadStereo: %v", err)
		}
		if n == 0 {
			t.Fatal("ReadStereo returned 0, nil, which would spin")
		}
	}
}

// TestDownmixFixture51Gains checks the fold of the 5.1 fixture against gains
// worked out by hand: each frame holds one impulse, so each output frame is
// one coefficient with no other channel to hide behind. It covers the order
// of the channels against the mask, which is the part a wrong channel order
// would get wrong.
func TestDownmixFixture51Gains(t *testing.T) {
	// left and right, per frame: the speaker in that frame and the two gains
	// it earns. Front goes to its own side, center and LFE to both, and the
	// surrounds to the side they are on. LFE is zero by default.
	want := []struct {
		name      string
		leftRight [2]float64
	}{
		{"front left", [2]float64{1, 0}},
		{"front right", [2]float64{0, 1}},
		{"front center", [2]float64{halfSqrt2, halfSqrt2}},
		{"LFE", [2]float64{0, 0}},
		{"back left", [2]float64{halfSqrt2, 0}},
		{"back right", [2]float64{0, halfSqrt2}},
	}

	d, err := NewDownmix(open51(t), DownmixOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got := d.Info().ChannelMask; got != 0x3f {
		t.Fatalf("ChannelMask = %#x, want the 5.1 mask 0x3f", got)
	}
	left, right := readStereo(t, d, 4)
	if len(left) != len(want) || len(right) != len(want) {
		t.Fatalf("folded %d left and %d right frames, want %d", len(left), len(right), len(want))
	}
	for i, tc := range want {
		amp := fixture51Levels[i]
		wl, wr := amp*tc.leftRight[0], amp*tc.leftRight[1]
		if math.Abs(left[i]-wl) > 1.0/32768 || math.Abs(right[i]-wr) > 1.0/32768 {
			t.Errorf("frame %d (%s) = (%v, %v), want (%v, %v)", i, tc.name, left[i], right[i], wl, wr)
		}
	}
}

// TestDownmixFixture51ConfigurableGains sets every gain to a different value
// and checks each channel's contribution is the one its speaker calls for.
func TestDownmixFixture51ConfigurableGains(t *testing.T) {
	g := StereoGains{Front: 0.75, Center: 0.5, Surround: 0.25, LFE: -0.125}
	d, err := NewDownmix(open51(t), DownmixOptions{Gains: &g})
	if err != nil {
		t.Fatal(err)
	}
	want := [][2]float64{
		{0.75, 0},        // front left
		{0, 0.75},        // front right
		{0.5, 0.5},       // front center
		{-0.125, -0.125}, // LFE, now included and negative
		{0.25, 0},        // back left
		{0, 0.25},        // back right
	}
	left, right := readStereo(t, d, 16)
	for i, w := range want {
		amp := fixture51Levels[i]
		if math.Abs(left[i]-amp*w[0]) > 1.0/32768 || math.Abs(right[i]-amp*w[1]) > 1.0/32768 {
			t.Errorf("frame %d = (%v, %v), want (%v, %v)", i, left[i], right[i], amp*w[0], amp*w[1])
		}
	}
	// Every channel earns a gain here, so nothing is left out.
	if notes := strings.Join(d.Notes(), " "); strings.Contains(notes, "left out") {
		t.Errorf("Notes = %q, want no channel left out with a gain on every kind", d.Notes())
	}
}

// TestDownmixBlockInvariance folds the fixture at every block size from one
// frame to more than the stream holds, and checks every result is the same bit
// for bit. The fold of a frame cannot depend on where a block starts.
func TestDownmixBlockInvariance(t *testing.T) {
	reference, refRight := readStereo(t, mustDownmix(t, open51(t)), 1024)
	for block := 1; block <= 8; block++ {
		left, right := readStereo(t, mustDownmix(t, open51(t)), block)
		if !slices.Equal(left, reference) || !slices.Equal(right, refRight) {
			t.Errorf("block %d: folded %v / %v, want %v / %v", block, left, right, reference, refRight)
		}
	}
}

// TestDownmixReadStereoShorterSlice checks that a slice shorter than its
// partner stops the read, that the frames past it stay in the stream, and that
// the reader does not move past a frame it did not fold.
func TestDownmixReadStereoShorterSlice(t *testing.T) {
	d := mustDownmix(t, open51(t))
	left := make([]float64, 6)
	right := make([]float64, 3)
	n, err := d.ReadStereo(left, right)
	if err != nil || n != 3 {
		t.Fatalf("ReadStereo = (%d, %v), want (3, nil)", n, err)
	}
	// The first three frames are front left, front right and center.
	wantL := []float64{0.5, 0, 0.125 * halfSqrt2}
	wantR := []float64{0, 0.25, 0.125 * halfSqrt2}
	for i := range n {
		if math.Abs(left[i]-wantL[i]) > 1.0/32768 || math.Abs(right[i]-wantR[i]) > 1.0/32768 {
			t.Errorf("frame %d = (%v, %v), want (%v, %v)", i, left[i], right[i], wantL[i], wantR[i])
		}
	}

	// The rest of the stream is still there, and starts at frame 3.
	left, right = make([]float64, 3), make([]float64, 3)
	n, err = d.ReadStereo(left, right)
	if err != nil || n != 3 {
		t.Fatalf("second ReadStereo = (%d, %v), want (3, nil)", n, err)
	}
	// Frame 3 is LFE at its default gain of zero, then back left and right.
	wantL = []float64{0, 0.03125 * halfSqrt2, 0}
	wantR = []float64{0, 0, 0.015625 * halfSqrt2}
	for i := range n {
		if math.Abs(left[i]-wantL[i]) > 1.0/32768 || math.Abs(right[i]-wantR[i]) > 1.0/32768 {
			t.Errorf("frame %d of the second read = (%v, %v), want (%v, %v)", i, left[i], right[i], wantL[i], wantR[i])
		}
	}
}

// TestDownmixEmptySlices checks the zero cases: an empty slice does nothing and
// consumes nothing, and an exhausted stream is io.EOF with no frames.
func TestDownmixEmptySlices(t *testing.T) {
	d := mustDownmix(t, open51(t))
	if n, err := d.ReadStereo([]float64{}, make([]float64, 4)); n != 0 || err != nil {
		t.Errorf("ReadStereo with an empty left = (%d, %v), want (0, nil)", n, err)
	}
	if n, err := d.ReadStereo([]float64(nil), []float64(nil)); n != 0 || err != nil {
		t.Errorf("ReadStereo(nil, nil) = (%d, %v), want (0, nil)", n, err)
	}
	// The empty reads consumed nothing, so the whole stream is still there.
	left, _ := readStereo(t, d, 16)
	if len(left) != 6 {
		t.Errorf("folded %d frames after empty reads, want all 6", len(left))
	}
	if n, err := d.ReadStereo(make([]float64, 4), make([]float64, 4)); n != 0 || !errors.Is(err, io.EOF) {
		t.Errorf("ReadStereo at the end = (%d, %v), want (0, EOF)", n, err)
	}
}

// mustDownmix builds a Downmix that the test expects to succeed.
func mustDownmix(t *testing.T, r *Reader) *Downmix {
	t.Helper()
	d, err := NewDownmix(r, DownmixOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// wav51 builds a six-channel WAV in the 5.1 order with a mask of mask, from
// one slice per channel holding float32 samples.
func wav51(t *testing.T, mask uint32, planes [][]float32) []byte {
	t.Helper()
	if len(planes) != 6 {
		t.Fatalf("%d planes, want 6", len(planes))
	}
	var payload bytes.Buffer
	for i := range planes[0] {
		for c := range planes {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(planes[c][i]))
			payload.Write(b[:])
		}
	}
	f := extFmt(6, 8000, 32, 32, ksGUID(wavFloat))
	binary.LittleEndian.PutUint32(f[20:], mask)
	return wav(f, uint32(payload.Len()), payload.Bytes())
}

// TestDownmixMonoAndStereoNoMask takes a stream with no mask as mono or
// stereo, which are the masks WAV gives those counts.
func TestDownmixMonoAndStereoNoMask(t *testing.T) {
	mono := wav(pcmFmt(wavPCM, 1, 8000, 16), 6, i16(0.5, -0.5, 0.25))
	d, err := NewDownmix(mustReader(t, mono), DownmixOptions{})
	if err != nil {
		t.Fatal(err)
	}
	left, right := readStereo(t, d, 3)
	// A mono stream is a center speaker, which goes to both at half power.
	want := []float64{0.5 * halfSqrt2, -0.5 * halfSqrt2, 0.25 * halfSqrt2}
	for i := range want {
		if math.Abs(left[i]-want[i]) > 1.0/32768 || math.Abs(right[i]-want[i]) > 1.0/32768 {
			t.Errorf("mono frame %d = (%v, %v), want (%v, %v)", i, left[i], right[i], want[i], want[i])
		}
	}

	// A stereo stream is its two channels, unchanged.
	stereo := wav(pcmFmt(wavPCM, 2, 8000, 16), 8, i16(0.5, -0.25, -0.5, 0.25))
	d, err = NewDownmix(mustReader(t, stereo), DownmixOptions{})
	if err != nil {
		t.Fatal(err)
	}
	left, right = readStereo(t, d, 3)
	wantL := []float64{0.5, -0.5}
	wantR := []float64{-0.25, 0.25}
	if !slices.Equal(left, wantL) || !slices.Equal(right, wantR) {
		t.Errorf("stereo folded to %v / %v, want %v / %v", left, right, wantL, wantR)
	}
}

func mustReader(t *testing.T, raw []byte) *Reader {
	t.Helper()
	r, err := NewReader(bytes.NewReader(raw), Layout{})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// TestDownmixNoMaskRefused checks that a stream of more than two channels with
// no speaker assignment is refused rather than folded in some guessed order,
// and that an explicit list is accepted for it.
func TestDownmixNoMaskRefused(t *testing.T) {
	// A six-channel plain-PCM header has no mask: 16-bit, six channels.
	raw := wav(pcmFmt(wavPCM, 6, 8000, 16), 12, make([]byte, 12))
	r := mustReader(t, raw)
	if got := r.Info().ChannelMask; got != 0 {
		t.Fatalf("ChannelMask = %#x, want none", got)
	}
	_, err := NewDownmix(r, DownmixOptions{})
	if err == nil {
		t.Fatal("folded a six-channel stream with no mask and no speaker list")
	}
	if !strings.Contains(err.Error(), "no speaker mask") {
		t.Errorf("error = %q, want it to say the mask is missing", err)
	}

	// The explicit list names the order, so the same stream folds.
	spk := []uint32{
		SpeakerFrontLeft, SpeakerFrontRight, SpeakerFrontCenter,
		SpeakerLowFrequency, SpeakerBackLeft, SpeakerBackRight,
	}
	d, err := NewDownmix(mustReader(t, raw), DownmixOptions{Speakers: spk})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(d.Speakers(), spk) {
		t.Errorf("Speakers = %#x, want %#x", d.Speakers(), spk)
	}
}

// TestDownmixExplicitSpeakers checks that an explicit list overrides a wrong
// header, that the override is noted, and that a list of the wrong length or
// with an invalid bit is refused.
func TestDownmixExplicitSpeakers(t *testing.T) {
	// A six-channel WAV whose mask claims a standard 5.1 order, folded as if
	// the file's last two channels were the surrounds rather than the backs.
	planes := fixture51Planes(t)
	raw := wav51(t, 0x3f, planes)

	spk := []uint32{
		SpeakerFrontLeft, SpeakerFrontRight, SpeakerFrontCenter,
		SpeakerLowFrequency, SpeakerSideLeft, SpeakerSideRight,
	}
	d, err := NewDownmix(mustReader(t, raw), DownmixOptions{Speakers: spk})
	if err != nil {
		t.Fatal(err)
	}
	if note := noteAbout(d.Notes(), "ignored"); note == "" {
		t.Errorf("Notes = %q, want one saying the stream's mask was ignored", d.Notes())
	}
	left, right := readStereo(t, d, 16)
	// The last two channels are now side speakers, which fold the same way as
	// backs, so the result matches the default fold.
	refL, refR := readStereo(t, mustDownmix(t, mustReader(t, raw)), 16)
	if !slices.Equal(left, refL) || !slices.Equal(right, refR) {
		t.Errorf("side speakers folded differently from back speakers: %v / %v vs %v / %v", left, right, refL, refR)
	}

	for _, tc := range []struct {
		name string
		spk  []uint32
	}{
		{"too few", spk[:5]},
		{"too many", append(slices.Clone(spk), SpeakerTopCenter)},
		{"two bits", sliceReplace(spk, 0, SpeakerFrontLeft|SpeakerFrontRight)},
		{"more than one bit", sliceReplace(spk, 0, 0b101)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewDownmix(mustReader(t, raw), DownmixOptions{Speakers: tc.spk}); err == nil {
				t.Error("accepted a speaker list that should be refused")
			}
		})
	}
}

// fixture51Planes is the fixture's samples as one slice per channel.
func fixture51Planes(t *testing.T) [][]float32 {
	t.Helper()
	wide := drainPlanar[float64](t, open51(t), 6, 16)
	planes := make([][]float32, 6)
	for c := range wide {
		planes[c] = make([]float32, len(wide[c]))
		for i, v := range wide[c] {
			planes[c][i] = float32(v)
		}
	}
	return planes
}

// sliceReplace returns s with index i set to v, as a new slice.
func sliceReplace(s []uint32, i int, v uint32) []uint32 {
	out := slices.Clone(s)
	out[i] = v
	return out
}

// TestDownmixHeightChannelLeftOut checks that a height channel, which has no
// place in a stereo pair, is left out and reported rather than folded
// somewhere arbitrary.
func TestDownmixHeightChannelLeftOut(t *testing.T) {
	// 7.1: FL, FR, FC, LFE, BL, BR, SL, SR. Put a top-front-left in place of
	// the side left, which no stereo fold can use. Bits sort ascending, so the
	// top-front-left lands in channel 7, after the side right.
	mask := SpeakerFrontLeft | SpeakerFrontRight | SpeakerFrontCenter | SpeakerLowFrequency |
		SpeakerBackLeft | SpeakerBackRight | SpeakerTopFrontLeft | SpeakerSideRight
	planes := [][]float32{
		{1}, {0.5}, {0.25}, {0.125}, {0.0625}, {0.03125}, {0.5}, {0.25},
	}
	var payload bytes.Buffer
	for c := range planes {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(planes[c][0]))
		payload.Write(b[:])
	}
	f := extFmt(8, 8000, 32, 32, ksGUID(wavFloat))
	binary.LittleEndian.PutUint32(f[20:], mask)
	raw := wav(f, uint32(payload.Len()), payload.Bytes())

	d, err := NewDownmix(mustReader(t, raw), DownmixOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if note := noteAbout(d.Notes(), "no place in a stereo fold"); !strings.Contains(note, "channel 7") {
		t.Errorf("Notes = %q, want channel 7 named as left out", d.Notes())
	}
	left, right := readStereo(t, d, 4)
	// The top speaker's 0.25 is gone. Left holds FL=1, FC=0.25 at half and
	// BL=0.0625 at half. Right holds FR=0.5, FC at half, BR=0.03125 at half
	// and SR=0.5 at half.
	wantL := 1 + 0.25*halfSqrt2 + 0.0625*halfSqrt2
	wantR := 0.5 + 0.25*halfSqrt2 + 0.03125*halfSqrt2 + 0.5*halfSqrt2
	if math.Abs(left[0]-wantL) > 1e-6 || math.Abs(right[0]-wantR) > 1e-6 {
		t.Errorf("folded (%v, %v), want (%v, %v)", left[0], right[0], wantL, wantR)
	}
}

// TestDownmixNoFoldableChannel checks that a stream whose every channel is
// left out is an error, not silence.
func TestDownmixNoFoldableChannel(t *testing.T) {
	f := extFmt(2, 8000, 32, 32, ksGUID(wavFloat))
	binary.LittleEndian.PutUint32(f[20:], SpeakerTopFrontLeft|SpeakerTopFrontRight)
	raw := wav(f, 0, nil)
	if _, err := NewDownmix(mustReader(t, raw), DownmixOptions{}); err == nil {
		t.Error("folded a stream of two height channels to stereo")
	}

	// A mask that names a different number of speakers than the stream has
	// channels is a broken header, not an order to guess.
	f = extFmt(2, 8000, 32, 32, ksGUID(wavFloat))
	binary.LittleEndian.PutUint32(f[20:], SpeakerFrontLeft)
	if _, err := NewDownmix(mustReader(t, wav(f, 0, nil)), DownmixOptions{}); err == nil {
		t.Error("accepted a mask that names one speaker for two channels")
	}
}

// TestDownmixRefusesIQ checks that an I/Q stream is refused: its two channels
// are one signal, not a speaker pair.
func TestDownmixRefusesIQ(t *testing.T) {
	raw := i16(0.5, -0.5, 0.25, 0.125)
	r, err := NewReader(bytes.NewReader(raw), Layout{Format: pcm.I16LE, Rate: 8000, IQ: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewDownmix(r, DownmixOptions{}); err == nil {
		t.Error("folded an I/Q stream as if I and Q were speakers")
	}
}

// TestDownmixBadGains checks that a non-finite gain is refused rather than
// poisoning the output.
func TestDownmixBadGains(t *testing.T) {
	for _, g := range []StereoGains{
		{Front: math.NaN()},
		{Center: math.Inf(1)},
		{Surround: math.Inf(-1)},
		{LFE: math.NaN()},
	} {
		g := g
		d, err := NewDownmix(open51(t), DownmixOptions{Gains: &g})
		if err == nil {
			t.Errorf("accepted the gains %+v", g)
			_ = d
		}
	}
}

// TestDownmixFloat32MatchesFloat64 checks that a float32 fold is the float64
// fold narrowed, bit for bit, since both sum in float64.
func TestDownmixFloat32MatchesFloat64(t *testing.T) {
	wide := drainPlanar[float64](t, open51(t), 6, 16)
	wantL, wantR := foldAll(t, wide)

	wantL32 := make([]float32, len(wantL))
	wantR32 := make([]float32, len(wantR))
	for i := range wantL {
		wantL32[i], wantR32[i] = float32(wantL[i]), float32(wantR[i])
	}

	gotL := make([]float32, 16)
	gotR := make([]float32, 16)
	d := mustDownmix(t, open51(t))
	var allL, allR []float32
	for {
		n, err := d.ReadStereo(gotL, gotR)
		allL = append(allL, gotL[:n]...)
		allR = append(allR, gotR[:n]...)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(allL, wantL32) || !slices.Equal(allR, wantR32) {
		t.Errorf("float32 fold = %v / %v, want %v / %v", allL, allR, wantL32, wantR32)
	}
}

// foldAll folds every channel of planes in one block and returns the result.
func foldAll(t *testing.T, planes [][]float64) (left, right []float64) {
	t.Helper()
	speakers := []uint32{
		SpeakerFrontLeft, SpeakerFrontRight, SpeakerFrontCenter,
		SpeakerLowFrequency, SpeakerBackLeft, SpeakerBackRight,
	}
	if len(planes) != len(speakers) {
		t.Fatalf("%d planes, want %d", len(planes), len(speakers))
	}
	left = make([]float64, len(planes[0]))
	right = make([]float64, len(planes[0]))
	n, err := FoldStereo(left, right, planes, speakers, DefaultStereoGains)
	if err != nil {
		t.Fatal(err)
	}
	return left[:n], right[:n]
}

// TestFoldStereoClipsNothing checks that the fold reports a sample past full
// scale rather than clipping it, and that a quiet fold does not report one.
func TestFoldStereoClipsNothing(t *testing.T) {
	// Front left and center both at full scale: the left output is 1+0.707.
	planes := [][]float64{{1}, {0}, {1}, {0}, {0}, {0}}
	left := make([]float64, 1)
	right := make([]float64, 1)
	speakers := []uint32{
		SpeakerFrontLeft, SpeakerFrontRight, SpeakerFrontCenter,
		SpeakerLowFrequency, SpeakerBackLeft, SpeakerBackRight,
	}
	if _, err := FoldStereo(left, right, planes, speakers, DefaultStereoGains); err != nil {
		t.Fatal(err)
	}
	if left[0] <= 1 {
		t.Errorf("left = %v, want it to pass full scale so the caller can decide", left[0])
	}
	if got := 1 + halfSqrt2; math.Abs(left[0]-got) > 1e-12 {
		t.Errorf("left = %v, want %v", left[0], got)
	}

	// The Downmix reports it in Notes the first time.
	d, err := NewDownmix(open51(t), DownmixOptions{Gains: &StereoGains{Front: 4, Center: 4, Surround: 4}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.ReadStereo(make([]float64, 6), make([]float64, 6)); err != nil {
		t.Fatal(err)
	}
	if note := noteAbout(d.Notes(), "full scale"); note == "" {
		t.Errorf("Notes = %q, want one about full scale", d.Notes())
	}
}

// TestDownmixZeroGainsSilence checks that a valid speaker list whose every gain
// is zero folds to silence rather than erroring: the speakers have places, the
// caller just asked for nothing from them.
func TestDownmixZeroGainsSilence(t *testing.T) {
	zero := StereoGains{}
	d, err := NewDownmix(open51(t), DownmixOptions{Gains: &zero})
	if err != nil {
		t.Fatal(err)
	}
	left, right := readStereo(t, d, 8)
	for i := range left {
		if left[i] != 0 || right[i] != 0 {
			t.Errorf("frame %d = (%v, %v), want silence", i, left[i], right[i])
		}
	}
}

// TestFoldStereoShortestSlice checks that FoldStereo stops at the shortest of
// the slices it is given, in any position.
func TestFoldStereoShortestSlice(t *testing.T) {
	speakers := []uint32{SpeakerFrontLeft, SpeakerFrontRight}
	planes := [][]float64{{1, 2, 3, 4}, {10, 20, 30, 40}}
	cases := []struct {
		name   string
		l, r   int
		planes []int
		want   int
	}{
		{"left shortest", 2, 4, []int{4, 4}, 2},
		{"right shortest", 4, 1, []int{4, 4}, 1},
		{"plane shortest", 4, 4, []int{4, 3}, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := [][]float64{planes[0][:tc.planes[0]], planes[1][:tc.planes[1]]}
			left := make([]float64, tc.l)
			right := make([]float64, tc.r)
			n, err := FoldStereo(left, right, p, speakers, DefaultStereoGains)
			if err != nil {
				t.Fatal(err)
			}
			if n != tc.want {
				t.Errorf("FoldStereo = %d, want %d", n, tc.want)
			}
		})
	}
}

// TestFoldStereoErrors checks the refusals: a speaker list of another length,
// a bit that is not one speaker, and every channel left out.
func TestFoldStereoErrors(t *testing.T) {
	planes := [][]float64{{0.5}, {0.25}}
	left := make([]float64, 1)
	right := make([]float64, 1)
	for _, tc := range []struct {
		name     string
		speakers []uint32
		gains    StereoGains
	}{
		{"short list", []uint32{SpeakerFrontLeft}, DefaultStereoGains},
		{"two bits", []uint32{SpeakerFrontLeft | SpeakerFrontRight, SpeakerFrontRight}, DefaultStereoGains},
		{"all zero", []uint32{0, 0}, DefaultStereoGains},
		{"all height", []uint32{SpeakerTopFrontLeft, SpeakerTopFrontRight}, DefaultStereoGains},
		{"NaN gain", []uint32{SpeakerFrontLeft, SpeakerFrontRight}, StereoGains{Front: math.NaN()}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := FoldStereo(left, right, planes, tc.speakers, tc.gains); err == nil {
				t.Error("accepted a fold that should be refused")
			}
		})
	}

	// A quiet frame of all zeros is silence, not an error: the speakers are
	// fine, the samples are zero.
	zero := [][]float64{{0}, {0}}
	if n, err := FoldStereo(left, right, zero, []uint32{SpeakerFrontLeft, SpeakerFrontRight}, DefaultStereoGains); n != 1 || err != nil || left[0] != 0 || right[0] != 0 {
		t.Errorf("FoldStereo of silence = (%d, %v) (%v, %v), want (1, nil) (0, 0)", n, err, left[0], right[0])
	}
}

// TestDownmixOutputMatchesReadPlanar checks that folding a whole stream gives
// the same result as the caller reading every channel with ReadPlanar and
// combining them, which is what the Downmix promises to save the caller.
func TestDownmixOutputMatchesReadPlanar(t *testing.T) {
	planes := drainPlanar[float64](t, open51(t), 6, 16)
	wantL, wantR := foldAll(t, planes)
	gotL, gotR := readStereo(t, mustDownmix(t, open51(t)), 1024)
	if !slices.Equal(gotL, wantL) || !slices.Equal(gotR, wantR) {
		t.Errorf("Downmix = %v / %v, want %v / %v", gotL, gotR, wantL, wantR)
	}
}

// TestDownmixSkip checks that skipping frames between reads folds the frames
// after them, as the caller asked.
func TestDownmixSkip(t *testing.T) {
	d := mustDownmix(t, open51(t))
	if _, err := d.Skip(4); err != nil {
		t.Fatal(err)
	}
	left, right := readStereo(t, d, 4)
	// Frames 4 and 5 are the back left and right.
	wantL := []float64{0.03125 * halfSqrt2, 0}
	wantR := []float64{0, 0.015625 * halfSqrt2}
	if !slices.Equal(left, wantL) || !slices.Equal(right, wantR) {
		t.Errorf("after a skip of 4: %v / %v, want %v / %v", left, right, wantL, wantR)
	}
}

// TestDownmixFixtureReadStereoAtEveryBlock folds the committed fixture through
// the Downmix and checks the impulses sit where the speaker order says, at a
// block size that does and does not divide the frame count.
func TestDownmixFixtureReadStereoAtEveryBlock(t *testing.T) {
	for _, block := range []int{1, 2, 4, 5, 6, 7, 64} {
		t.Run(fmt.Sprint("block", block), func(t *testing.T) {
			left, right := readStereo(t, mustDownmix(t, open51(t)), block)
			for c, amp := range fixture51Levels {
				gl, gr := DefaultStereoGains.gainsFor(
					[]uint32{
						SpeakerFrontLeft, SpeakerFrontRight, SpeakerFrontCenter,
						SpeakerLowFrequency, SpeakerBackLeft, SpeakerBackRight,
					}[c])
				if math.Abs(left[c]-amp*gl) > 1.0/32768 || math.Abs(right[c]-amp*gr) > 1.0/32768 {
					t.Errorf("channel %d folded to (%v, %v), want (%v, %v)", c, left[c], right[c], amp*gl, amp*gr)
				}
			}
		})
	}
}

// TestDownmixOverflowAtWriter checks the overflow policy end to end: the fold
// itself does not clip and reports a sample past full scale, and a Writer given
// that output clips it to the integer format and records the clip in its own
// Info, which is the same rule as any other sample a caller hands it.
func TestDownmixOverflowAtWriter(t *testing.T) {
	g := StereoGains{Front: 4, Center: 4, Surround: 4}
	d, err := NewDownmix(open51(t), DownmixOptions{Gains: &g})
	if err != nil {
		t.Fatal(err)
	}
	left, right := readStereo(t, d, 8)
	if left[0] <= 1 {
		t.Fatalf("left frame 0 = %v, want past full scale before any writer sees it", left[0])
	}
	if note := noteAbout(d.Notes(), "full scale"); note == "" {
		t.Errorf("fold Notes = %q, want one about full scale", d.Notes())
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "fold.wav")
	out, err := Create(path, Layout{Format: pcm.I16LE, Rate: 8000, Channels: 2})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := out.WritePlanar([][]float64{left, right}); err != nil {
		t.Fatal(err)
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}
	if note := noteAbout(out.Info().Notes, "clipped"); note == "" {
		t.Errorf("Writer Notes = %q, want one about clipping the folded sample", out.Info().Notes)
	}

	// The clipped file reads back with the rail where the fold passed it.
	r, err := Open(path, Layout{})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close() //nolint:errcheck // read only
	got := drainPlanar[float64](t, r, 2, 8)
	if got[0][0] != 1-1.0/32768 {
		t.Errorf("written left frame 0 = %v, want the positive rail", got[0][0])
	}
}
