//! Jarvis: a Mixed recording transcribed per source.
//!
//! The recorder delivers the microphone and the system audio as two
//! sample-aligned 16 kHz channels. If the microphone holds a copy of the
//! speakers, their echo is cancelled out of it first ([`cancel_echo`],
//! WebRTC's AEC3), then each
//! channel is cut into speech segments with Silero (`get_speech_timestamps`,
//! keeping short replies), or by loudness with VAD off. Segments become
//! turns: one source's speech, until the other source talks in a pause or it
//! pauses for longer than [`MAX_GAP`]. Each turn is transcribed on its own,
//! so two people talking at once both come through, and the texts are put
//! back in time order: one line per change of speaker, labelled
//! "Me:"/"Them:" unless the labels are switched off.
//!
//! Design after anarlog's two-channel transcripts (MIT): one channel per
//! party, VAD per channel, merged by start time, with bleed suppression.

use std::ops::Range;

use log::{debug, warn};
use rustfft::{num_complex::Complex32, FftPlanner};

use crate::audio_toolkit::chunking::join_transcripts;
use crate::audio_toolkit::constants::WHISPER_SAMPLE_RATE;

const RATE: usize = WHISPER_SAMPLE_RATE as usize;

/// Same-source speech closer than this stays one turn, unless the other
/// source speaks in between. Longer silences are left out of the audio a
/// model sees (where some models make up words).
const MAX_GAP: usize = RATE * 3 / 2;
/// Audio kept around a turn, so its first and last words aren't clipped.
const PAD: usize = RATE / 5;
/// The shortest clip handed to a model (as `stop_recording` pads a short
/// recording).
const MIN_CLIP: usize = RATE * 5 / 4;

/// The echo canceller's frame: 10 ms.
const AEC_FRAME: usize = RATE / 100;
/// How far ahead of the microphone the canceller hears the system channel:
/// the recorder lets that channel trail the microphone by up to 150 ms
/// (`MAX_LAG_MS` in the vendored recorder's `mixed.rs`), and the canceller
/// only removes an echo that comes after its reference.
const AEC_RENDER_LEAD: usize = 150 * RATE / 1000;
/// The canceller's own delay: its output trails its input by this many
/// samples (AEC3's 64-sample blocks, framed and overlap-added).
const AEC_LATENCY: usize = 128;
/// System audio the canceller counts as playing: AEC3's active-render level
/// (100 on the 16-bit scale, about -50 dBFS RMS).
const AEC_PLAYING_LEVEL: f32 = 100.0 / 32768.0;
/// The system channel is turned up for the canceller until its loud frames
/// (the 90th percentile of its audible ones) reach this (about -30 dBFS
/// RMS), short of its peaks passing this: played quietly but turned up
/// loud, it still echoes, and AEC3 only adapts to audio above
/// [`AEC_PLAYING_LEVEL`]. Its filter takes the gain in its stride. The
/// microphone likewise, by its frames where the speakers play and their
/// echo follows, and its output turned back down: AEC3 counts its filter
/// converged only on a microphone above about -56 dBFS (50 on the 16-bit
/// scale), so a quiet echo heard by a quiet microphone (-72 dBFS) was
/// found but never cancelled.
const AEC_REFERENCE_LEVEL: f32 = 0.03;
const AEC_REFERENCE_PEAK: f32 = 0.5;
/// Before the recording is run through it, the canceller adapts on the
/// frames where the speakers play and the echo after them (this many
/// frames: 700 ms, for the reference's lead, an echo up to
/// [`PATH_MAX_TRAIL`] late, and its decay): all of them once (the echo may
/// only be clear after a stretch of both talking), then, in a short take,
/// again from the start until it has heard this many frames of them playing
/// (10 s: AEC3 leaves its start-up state, and its headset detector decides,
/// after about 6 s of it), but going round again stops at this many frames
/// in all (120 s; the first time through is never cut short).
/// Only if they last at least this many frames (1 s) are they looped:
/// round and round a few frames, its filter would learn to predict even
/// the user's own sounds. (A take that short is then too short to find an
/// echo in, and is left as it is, echo or not.) Then this many frames of
/// silence (500 ms).
const AEC_ADAPT_TAIL: usize = 70;
const AEC_ADAPT_PLAYING: usize = 1000;
const AEC_ADAPT_MAX: usize = 12000;
const AEC_LOOP_MIN: usize = 100;
const AEC_PAUSE: usize = 50;
/// After adapting, the canceller has converged on an echo path if its echo
/// return loss estimate has moved (by more than this, in dB) from where it
/// started. AEC3 updates it only where its filter has converged (takes out
/// at least half of what the microphone hears), each time 10% of its linear
/// ratio: 0.46 dB the first time. Not proof of an echo: under loud playback
/// a quiet voice, or anything else the microphone hears, can be partly
/// predicted from the speakers by chance, and over a long take that moves
/// it as far as real echo does (50 dB). Hence [`PATH_FOUND`] as well.
const AEC_FOUND_ERL: f64 = 0.1;

/// The echo check (see [`echo_paths`]): frames of 1.024 s, half overlapping
/// (a lag of up to half that is told apart; frames twice as long found
/// less in short takes); blocks of the frames where the speakers play that
/// start within this many hops of the block's first (about 6 s: the device
/// clocks drifting apart, or the recorder realigning the channels, moves an
/// echo by under a millisecond within one, also where the speakers only
/// play now and then); the band compared (Hz: under it hum and rumble,
/// above it hardly any speech); frequencies where either channel is this
/// far under its average (power, 30 dB) left out, holding nothing but
/// noise.
const PATH_FRAME: usize = 16384;
const PATH_HOP: usize = PATH_FRAME / 2;
const PATH_BLOCK: usize = 12;
const PATH_BAND: Range<usize> = 100..7000;
const PATH_QUIET: f32 = 1e-3;
/// A take shorter than this (250 ms) isn't checked, and so left alone:
/// unrelated sounds of 100 ms or less peaked as high as 18.
const PATH_MIN: usize = RATE / 4;
/// The delays an echo is looked for at, those the canceller takes one out
/// at: up to 145 ms ahead of the system channel (heard [`AEC_RENDER_LEAD`]
/// ahead, the echo must come after it: 145 ms early AEC3 took out 49 dB,
/// 150 ms early 4 dB) and up to 400 ms behind it (50 dB; 450 ms, under 1).
const PATH_MAX_LEAD: usize = AEC_RENDER_LEAD - 5 * RATE / 1000;
const PATH_MAX_TRAIL: usize = 400 * RATE / 1000;
/// The microphone holds a copy of the speakers if, in a block, the
/// correlation peaks at least this far above its spread (RMS) at the other
/// lags. Real echo in recorded speech, 12 s or more of it: 19 and up (to
/// over 1000), down to 52 dB under the speakers, 20 dB under a voice
/// talking all through, over clock drift, realignment and a room's
/// reverberation, from 140 ms early to 400 ms late; short bursts every
/// 15 s, realigned after each, from 22 at 52 dB under the speakers (13 at
/// 60); in a 3 s take, 19 and up in nine cases of ten (8.5 at 46 dB under
/// and 400 ms late). Unrelated, in up to 300 s: independent recorded voices
/// at most 9, music against a quiet voice at most 12, takes of 250 ms to
/// 1 s at most 11. Echo 30 dB under a voice talking all through can fall
/// short, as it would in a transcript.
const PATH_FOUND: f32 = 16.0;
/// Once a block passes [`PATH_FOUND`], the canceller's output replaces the
/// microphone in each block that passes this (real echo under 8 only where
/// it is 30 dB or more under a voice talking all through; unrelated sounds
/// mostly 4 to 7), from [`PATH_MAX_LEAD`] before it to [`AEC_ADAPT_TAIL`]
/// after it, faded in and out over this (100 ms). Elsewhere, as where the
/// user switched to headphones, the microphone is left as it is.
const PATH_NEAR: f32 = 8.0;
const CANCEL_FADE: usize = RATE / 10;

/// Envelope resolution for the echo checks: 20 ms.
const ENV_FRAME: usize = RATE / 50;
/// How far the microphone's copy of the speakers may trail the system
/// channel (output and input latency), or lead it (the system channel is
/// queued behind the microphone by up to the recorder's lag limit).
const ECHO_MAX_TRAIL: usize = 300 * RATE / 1000 / ENV_FRAME;
const ECHO_MAX_LEAD: usize = 200 * RATE / 1000 / ENV_FRAME;
/// The text backstop drops a microphone turn only when it sounded like the
/// speakers (envelope correlation at least this) and its words repeat
/// theirs in order: nearly all of them, between a few and a short phrase's
/// worth (what the canceller lets through is short; this also bounds the
/// matching).
const ECHO_TEXT_CORRELATION: f32 = 0.5;
const ECHO_TEXT_SHARE: f32 = 0.9;
const ECHO_TEXT_MIN_WORDS: usize = 4;
const ECHO_TEXT_MAX_WORDS: usize = 60;
/// Loudness-based speech: frames above -70 dBFS and, when the channel has a
/// noise floor, this far above it (RMS, 10 dB) or halfway (in dB) to the
/// loud frames, whichever is lower; bridged over 300 ms pauses. A noise
/// floor: the loud frames at least this far above the quiet ones (RMS,
/// 10 dB), and the frames under that line steady, within this much of each
/// other (RMS, 6 dB), as a fan or a room is and speech never is.
const LOUD_ABOVE_NOISE: f32 = 3.16;
const LOUD_RANGE: f32 = 3.16;
const LOUD_STEADY: f32 = 2.0;
const LOUD_MIN_LEVEL: f32 = 3e-4;
const LOUD_GAP_FRAMES: usize = 15;

/// Who spoke: the microphone, or the system audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Me,
    Them,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Me => "Me",
            Source::Them => "Them",
        }
    }
}

/// A Mixed recording: both channels over the whole recording (not cut by
/// VAD), at 16 kHz, the same length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceTracks {
    pub mic: Vec<f32>,
    pub system: Vec<f32>,
}

impl SourceTracks {
    /// Samples per channel.
    pub fn frames(&self) -> usize {
        self.mic.len().min(self.system.len())
    }

    pub fn track(&self, source: Source) -> &[f32] {
        match source {
            Source::Me => &self.mic,
            Source::Them => &self.system,
        }
    }
}

/// One source's stretch of speech, in samples of its channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub source: Source,
    pub range: Range<usize>,
}

/// Turns, in time order, from each source's speech segments: a segment
/// joins the turn before it if that turn is the same source's, the gap is
/// at most [`MAX_GAP`], and the other source says nothing during the gap
/// (so stretches of the user's own speech either side of echo that was
/// taken out stay apart, and the echo out of the audio a model hears).
pub fn plan_turns(me: &[Range<usize>], them: &[Range<usize>]) -> Vec<Turn> {
    let other = |source: Source| match source {
        Source::Me => them,
        Source::Them => me,
    };
    let mut segments: Vec<Turn> = me
        .iter()
        .map(|range| Turn {
            source: Source::Me,
            range: range.clone(),
        })
        .chain(them.iter().map(|range| Turn {
            source: Source::Them,
            range: range.clone(),
        }))
        .filter(|turn| !turn.range.is_empty())
        .collect();
    // Stable: at the same start, the microphone's segment comes first.
    segments.sort_by_key(|turn| turn.range.start);
    let mut turns: Vec<Turn> = Vec::new();
    for segment in segments {
        match turns.last_mut() {
            Some(last)
                if last.source == segment.source
                    && segment.range.start <= last.range.end + MAX_GAP
                    && !other(segment.source)
                        .iter()
                        .any(|range| overlaps(range, &gap(&last.range, &segment.range))) =>
            {
                last.range.end = last.range.end.max(segment.range.end);
            }
            _ => turns.push(segment),
        }
    }
    turns
}

/// The audio a model transcribes for `range` of `track`: padded on both
/// sides, and to [`MIN_CLIP`] with silence.
pub fn clip(track: &[f32], range: &Range<usize>) -> Vec<f32> {
    let padded = padded(track, range);
    let mut clip = track[padded].to_vec();
    if clip.len() < MIN_CLIP {
        clip.resize(MIN_CLIP, 0.0);
    }
    clip
}

/// The length of [`clip`]`(track, range)`.
pub fn clip_len(track: &[f32], range: &Range<usize>) -> usize {
    padded(track, range).len().max(MIN_CLIP)
}

fn padded(track: &[f32], range: &Range<usize>) -> Range<usize> {
    let start = range.start.saturating_sub(PAD).min(track.len());
    let end = (range.end + PAD).min(track.len()).max(start);
    start..end
}

/// What [`cancel_echo`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EchoCancelling {
    /// The echo was cancelled out of the microphone (where it was heard).
    Done,
    /// Nothing audible was played: the microphone is left as it is.
    NothingPlayed,
    /// The speakers played but the microphone didn't hear them (headphones):
    /// the microphone is left as it is.
    NoEcho,
}

/// Cancels the speakers' echo out of the microphone channel, in place:
/// WebRTC's echo canceller (AEC3, the one calls use, via `sonora`) with the
/// system channel as its reference. What is left is the user's own voice,
/// also while both talk at once. `None` if `is_cancelled` turned true
/// meanwhile (checked about every second of audio; the microphone is then
/// partly processed).
///
/// The microphone is left alone unless it holds a copy of the speakers
/// ([`echo_paths`]), and then changed only around where it does
/// ([`PATH_NEAR`]): on headphones AEC3 can still take for echo, and dampen,
/// a quiet voice under loud playback, or what follows a sound. The whole
/// recording is at hand, so the canceller then first adapts on where the
/// speakers play ([`AEC_ADAPT_PLAYING`]): started cold, AEC3 takes every
/// sound for echo for seconds, the user's first words with it. If its
/// filter still never converged ([`AEC_FOUND_ERL`]), the microphone is left
/// alone too.
pub fn cancel_echo(
    mic: &mut [f32],
    system: &[f32],
    is_cancelled: &dyn Fn() -> bool,
) -> Option<EchoCancelling> {
    // Step `j` hears system frame `j` and microphone frame `j - lead`.
    let lead = AEC_RENDER_LEAD / AEC_FRAME;
    let steps = mic.len().div_ceil(AEC_FRAME) + lead;
    let mut levels = Vec::with_capacity(steps);
    for j in 0..steps {
        if j % 100 == 0 && is_cancelled() {
            return None;
        }
        levels.push(rms(&aec_frame(system, j * AEC_FRAME)));
    }
    let Some(gain) = reference_gain(system, &levels) else {
        return Some(EchoCancelling::NothingPlayed);
    };
    let playing: Vec<bool> = levels
        .iter()
        .map(|&level| level * gain > AEC_PLAYING_LEVEL)
        .collect();
    drop(levels);
    if !playing.contains(&true) {
        // Nothing loud enough for the canceller (a full-scale click
        // capped the gain): it would do nothing.
        return Some(EchoCancelling::NothingPlayed);
    }
    let compared = echo_paths(mic, system, &playing, is_cancelled)?;
    let path = compared
        .iter()
        .map(|block| block.path)
        .max_by(|a, b| a.ratio.total_cmp(&b.ratio));
    let path = match path {
        Some(path) if path.ratio > PATH_FOUND => path,
        path => {
            debug!("echo check: no copy of the speakers in the microphone (best: {path:?})");
            return Some(EchoCancelling::NoEcho);
        }
    };
    let cancel_in = cancel_spans(&compared);
    let blocks = compared
        .iter()
        .filter(|block| block.path.ratio > PATH_NEAR)
        .count();
    let compared_blocks = compared.len();
    let cancelled_for: usize = cancel_in
        .iter()
        .map(|span| span.end.min(mic.len()).saturating_sub(span.start))
        .sum();
    drop(compared);
    let adapt_on = with_tail(&playing, AEC_ADAPT_TAIL);
    let heard_levels: Vec<f32> = (0..steps)
        .filter(|&j| adapt_on[j])
        .filter_map(|j| j.checked_sub(lead))
        .map(|k| rms(&aec_frame(mic, k * AEC_FRAME)))
        .filter(|&level| level > 0.0)
        .collect();
    let near_gain = louder_for_canceller(heard_levels, mic).unwrap_or(1.0);
    let stream = sonora::StreamConfig::new(RATE as u32, 1);
    let mut canceller = sonora::AudioProcessing::builder()
        .config(sonora::Config {
            echo_canceller: Some(sonora::config::EchoCanceller::default()),
            ..Default::default()
        })
        .capture_config(stream)
        .render_config(stream)
        .build();
    let far_at = |j: usize| {
        let mut far = aec_frame(system, j * AEC_FRAME);
        far.iter_mut().for_each(|sample| *sample *= gain);
        far
    };
    let near_at = |mic: &[f32], j: usize| match j.checked_sub(lead) {
        Some(k) => {
            let mut near = aec_frame(mic, k * AEC_FRAME);
            near.iter_mut().for_each(|sample| *sample *= near_gain);
            near
        }
        None => [0.0; AEC_FRAME],
    };
    let mut out = [0.0f32; AEC_FRAME];
    let mut run = || -> Result<Option<EchoCancelling>, sonora::Error> {
        // Adapt: to the room's echo, or to there being none.
        let adapt: Vec<usize> = (0..steps).filter(|&j| adapt_on[j]).collect();
        let loops = adapt.len() >= AEC_LOOP_MIN;
        let mut heard = 0;
        let mut unknown_loss = None;
        for (fed, &j) in adapt.iter().cycle().enumerate() {
            let again = fed >= adapt.len();
            if again && (!loops || heard >= AEC_ADAPT_PLAYING || fed >= AEC_ADAPT_MAX) {
                break;
            }
            if fed % 100 == 0 && is_cancelled() {
                return Ok(None);
            }
            aec_step(&mut canceller, &far_at(j), &near_at(mic, j), &mut out)?;
            unknown_loss.get_or_insert(canceller.statistics().echo_return_loss);
            heard += usize::from(playing[j]);
        }
        let stats = canceller.statistics();
        let loss = stats.echo_return_loss;
        let moved = unknown_loss
            .flatten()
            .zip(loss)
            .map(|(unknown, loss)| loss - unknown);
        debug!(
            "echo check: {path:?}, a copy in {blocks} of {} blocks ({:.1} s of {:.1} s); microphone turned up {:.1} dB; echo return loss moved {moved:.2?} dB (now {loss:.1?}), ERLE {:.1?} dB, delay {:?} ms, after {} adapting frames ({heard} playing)",
            compared_blocks,
            cancelled_for as f32 / RATE as f32,
            mic.len() as f32 / RATE as f32,
            20.0 * near_gain.log10(),
            stats.echo_return_loss_enhancement,
            stats.delay_ms,
            adapt.len()
        );
        let echo_found = moved.is_some_and(|moved| moved > AEC_FOUND_ERL);
        drop(adapt);
        if !echo_found {
            return Ok(Some(EchoCancelling::NoEcho));
        }
        // A pause, so what played then isn't taken for what plays next.
        let silence = [0.0f32; AEC_FRAME];
        for _ in 0..AEC_PAUSE {
            aec_step(&mut canceller, &silence, &silence, &mut out)?;
        }
        // The recording, from the system channel's start (the microphone is
        // silent before its own), and on until the canceller has given
        // back its last sample. Its output trails its input, so it goes
        // into microphone audio that has already been read, and not yet
        // written: where the copy was heard, faded in from what was there.
        for j in 0..steps + AEC_LATENCY.div_ceil(AEC_FRAME) {
            if j % 100 == 0 && is_cancelled() {
                return Ok(None);
            }
            let near = near_at(mic, j);
            aec_step(&mut canceller, &far_at(j), &near, &mut out)?;
            let at = (j as isize - lead as isize) * AEC_FRAME as isize - AEC_LATENCY as isize;
            let (from, to) = (at.max(0), (at + AEC_FRAME as isize).min(mic.len() as isize));
            if from < to {
                let cleaned = &out[(from - at) as usize..(to - at) as usize];
                for (i, &cleaned) in (from as usize..to as usize).zip(cleaned) {
                    let weight = cancel_weight(&cancel_in, i);
                    mic[i] = cleaned / near_gain * weight + mic[i] * (1.0 - weight);
                }
            }
        }
        Ok(Some(EchoCancelling::Done))
    };
    match run() {
        Ok(done) => done,
        Err(e) => {
            // Keep the user's speech over removing the speakers'.
            warn!("Mixed capture: echo cancellation failed ({e}); the microphone is used as it is");
            Some(EchoCancelling::Done)
        }
    }
}

/// How far the system channel is turned up for the canceller (see
/// [`AEC_REFERENCE_LEVEL`]), from its frames' `levels`; `None` if nothing
/// in it is audible (all of it under -70 dBFS).
fn reference_gain(system: &[f32], levels: &[f32]) -> Option<f32> {
    let audible: Vec<f32> = levels
        .iter()
        .copied()
        .filter(|&level| level > LOUD_MIN_LEVEL)
        .collect();
    louder_for_canceller(audible, system)
}

/// How far `audio` is turned up for the canceller (see
/// [`AEC_REFERENCE_LEVEL`]), from the `levels` of the frames that count;
/// `None` if there are none.
fn louder_for_canceller(mut levels: Vec<f32>, audio: &[f32]) -> Option<f32> {
    if levels.is_empty() {
        return None;
    }
    levels.sort_by(f32::total_cmp);
    let loud = levels[levels.len() * 9 / 10];
    let peak = audio.iter().fold(0.0f32, |peak, &s| peak.max(s.abs()));
    Some(
        (AEC_REFERENCE_LEVEL / loud)
            .min(AEC_REFERENCE_PEAK / peak)
            .max(1.0),
    )
}

/// Where the microphone holds a copy of the speakers: see [`echo_paths`].
#[derive(Clone, Copy, PartialEq)]
struct EchoPath {
    /// The correlation peak, against its spread at the other lags.
    ratio: f32,
    /// Samples the microphone trails the system channel by (negative: it
    /// leads it).
    lag: isize,
}

impl std::fmt::Debug for EchoPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ms = self.lag as f32 * 1000.0 / RATE as f32;
        write!(f, "correlation peak {:.1} at {ms:.1} ms", self.ratio)
    }
}

/// A stretch of the recording [`echo_paths`] compared, and what it found
/// there.
#[derive(Clone, Debug)]
struct Compared {
    /// From its first frame's start to its last one's end, in samples.
    span: Range<usize>,
    path: EchoPath,
}

/// Whether, and where, the microphone holds a copy of the speakers: the
/// cross-correlation of the two channels, every frequency weighted alike
/// (GCC-PHAT: a voice's loud low harmonics don't outweigh the rest), over
/// the frames where the speakers play ([`PATH_FRAME`]), summed by block.
/// An echo is the same sharp peak, at its delay (the room's direct path),
/// in every frame, so it adds up; two unrelated sounds, even two voices,
/// add up to none. For each block, the peak over the lags an echo can have
/// (from [`PATH_MAX_LEAD`] early to [`PATH_MAX_TRAIL`] late), against the
/// spread at the other lags. None if the speakers never play or the take
/// is too short ([`PATH_MIN`]); `None` on a cancel.
fn echo_paths(
    mic: &[f32],
    system: &[f32],
    playing: &[bool],
    is_cancelled: &dyn Fn() -> bool,
) -> Option<Vec<Compared>> {
    let len = mic.len().min(system.len());
    if len < PATH_MIN {
        return Some(Vec::new());
    }
    let width = PATH_FRAME.min(len);
    // A frame every hop, the last one up to the end.
    let starts: Vec<usize> = (0..)
        .map(|k| k * PATH_HOP)
        .take_while(|&start| start + width < len)
        .chain(std::iter::once(len - width))
        .filter(|&start| {
            let frames = start / AEC_FRAME..(start + width).div_ceil(AEC_FRAME);
            playing
                .iter()
                .skip(frames.start)
                .take(frames.len())
                .any(|&p| p)
        })
        .collect();
    if starts.is_empty() {
        return Some(Vec::new());
    }
    // Blocks: the frames from one up to PATH_BLOCK hops later.
    let mut blocks = Vec::new();
    let mut rest = &starts[..];
    while let Some(&first) = rest.first() {
        let (block, after) =
            rest.split_at(rest.partition_point(|&start| start < first + PATH_BLOCK * PATH_HOP));
        blocks.push(block);
        rest = after;
    }
    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(PATH_FRAME);
    let inverse = planner.plan_fft_inverse(PATH_FRAME);
    let mut scratch = vec![
        Complex32::default();
        forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len())
    ];
    let window: Vec<f32> = (0..width)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / width as f32).cos())
        .collect();
    let band = PATH_FRAME * PATH_BAND.start / RATE..PATH_FRAME * PATH_BAND.end / RATE;
    let mut both = vec![Complex32::default(); PATH_FRAME];
    // Per frequency in the band: the microphone's and the system channel's
    // (real, imaginary) parts (each twice over), and powers.
    let mut spectra = vec![[0.0f32; 6]; band.len()];
    let mut sum = vec![Complex32::default(); PATH_FRAME];
    let lags = -(PATH_MAX_LEAD as isize)..=PATH_MAX_TRAIL as isize;
    let mut compared = Vec::with_capacity(blocks.len());
    // (Plain arithmetic in the loops: unoptimised, as in a dev build, the
    // complex type's operators are many times slower.)
    for block in blocks {
        if is_cancelled() {
            return None;
        }
        sum.fill(Complex32::default());
        for &start in block {
            // Both channels in one transform: the microphone as its real
            // part, the system channel as its imaginary part.
            let (mic, system) = (&mic[start..start + width], &system[start..start + width]);
            for i in 0..width {
                both[i] = Complex32::new(mic[i] * window[i], system[i] * window[i]);
            }
            both[width..].fill(Complex32::default());
            forward.process_with_scratch(&mut both, &mut scratch);
            // Apart again: with z the transform at k and w at -k, the
            // microphone's is z + w*, the system channel's (z - w*) / i.
            let (mut mic_power, mut system_power) = (0.0f32, 0.0f32);
            for (j, k) in band.clone().enumerate() {
                let (z, w) = (both[k], both[PATH_FRAME - k]);
                let (mr, mi, xr, xi) = (z.re + w.re, z.im - w.im, z.im + w.im, w.re - z.re);
                let (mp, xp) = (mr * mr + mi * mi, xr * xr + xi * xi);
                spectra[j] = [mr, mi, xr, xi, mp, xp];
                mic_power += mp;
                system_power += xp;
            }
            let mic_floor = mic_power / band.len() as f32 * PATH_QUIET;
            let system_floor = system_power / band.len() as f32 * PATH_QUIET;
            for (j, k) in band.clone().enumerate() {
                let [mr, mi, xr, xi, mp, xp] = spectra[j];
                // The microphone's times the system channel's conjugate,
                // over its magnitude.
                let magnitude = (mp * xp).sqrt();
                if mp > mic_floor && xp > system_floor && magnitude > 0.0 {
                    sum[k].re += (mr * xr + mi * xi) / magnitude;
                    sum[k].im += (mi * xr - mr * xi) / magnitude;
                }
            }
        }
        inverse.process_with_scratch(&mut sum, &mut scratch);
        // Positive frequencies only: the real part is the correlation.
        let at = |lag: isize| sum[lag.rem_euclid(PATH_FRAME as isize) as usize].re;
        let Some(peak) = lags
            .clone()
            .max_by(|&a, &b| at(a).abs().total_cmp(&at(b).abs()))
        else {
            continue;
        };
        let others = lags.clone().filter(|&lag| lag != peak);
        let spread = (others.clone().map(|lag| at(lag).powi(2)).sum::<f32>()
            / others.count().max(1) as f32)
            .sqrt();
        if spread > 0.0 {
            compared.push(Compared {
                span: block[0]..block[block.len() - 1] + width,
                path: EchoPath {
                    ratio: at(peak).abs() / spread,
                    lag: peak,
                },
            });
        }
    }
    Some(compared)
}

/// Where the canceller's output replaces the microphone: around each block
/// where the speakers' copy was heard ([`PATH_NEAR`]), in order, apart.
fn cancel_spans(compared: &[Compared]) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::new();
    for block in compared.iter().filter(|block| block.path.ratio > PATH_NEAR) {
        let span = block.span.start.saturating_sub(PATH_MAX_LEAD)
            ..block.span.end + AEC_ADAPT_TAIL * AEC_FRAME;
        match spans.last_mut() {
            Some(last) if span.start <= last.end + 2 * CANCEL_FADE => {
                last.end = last.end.max(span.end)
            }
            _ => spans.push(span),
        }
    }
    spans
}

/// How much of the canceller's output goes into the microphone at sample
/// `at`: all of it within `spans`, none [`CANCEL_FADE`] or more away.
fn cancel_weight(spans: &[Range<usize>], at: usize) -> f32 {
    let next = spans.partition_point(|span| span.end <= at);
    let near = |distance: usize| 1.0 - (distance as f32 / CANCEL_FADE as f32).min(1.0);
    let ahead = spans
        .get(next)
        .map_or(0.0, |span| near(span.start.saturating_sub(at)));
    let behind = next
        .checked_sub(1)
        .map_or(0.0, |before| near(at + 1 - spans[before].end));
    ahead.max(behind)
}

/// One frame through the canceller: `far`, the system channel (the
/// reference), then `near`, the microphone; the cleaned frame goes to `out`.
/// The system channel is fed [`AEC_RENDER_LEAD`] ahead: the canceller must
/// hear the speakers before the microphone does, and the system channel can
/// trail the microphone by up to the recorder's lag.
fn aec_step(
    canceller: &mut sonora::AudioProcessing,
    far: &[f32; AEC_FRAME],
    near: &[f32; AEC_FRAME],
    out: &mut [f32; AEC_FRAME],
) -> Result<(), sonora::Error> {
    let mut far_out = [0.0f32; AEC_FRAME];
    canceller.process_render_f32(&[far], &mut [&mut far_out])?;
    canceller.process_capture_f32(&[near], &mut [out])
}

/// The frame of `track` from `start`, silence past its end.
fn aec_frame(track: &[f32], start: usize) -> [f32; AEC_FRAME] {
    let mut frame = [0.0f32; AEC_FRAME];
    if start < track.len() {
        let part = &track[start..(start + AEC_FRAME).min(track.len())];
        frame[..part.len()].copy_from_slice(part);
    }
    frame
}

/// `flags`, each set flag carried on to the `reach` after it.
fn with_tail(flags: &[bool], reach: usize) -> Vec<bool> {
    let mut last = None;
    flags
        .iter()
        .enumerate()
        .map(|(j, &flag)| {
            if flag {
                last = Some(j);
            }
            last.is_some_and(|l| j - l <= reach)
        })
        .collect()
}

fn rms(audio: &[f32]) -> f32 {
    (audio.iter().map(|s| s * s).sum::<f32>() / audio.len().max(1) as f32).sqrt()
}

/// Mean power of `audio` (0 when empty).
pub fn power(audio: &[f32]) -> f64 {
    audio.iter().map(|&s| f64::from(s * s)).sum::<f64>() / audio.len().max(1) as f64
}

/// The change from power `before` to `after`, in dB (0 when either is 0):
/// for the log, what the canceller took out.
pub fn change_db(before: f64, after: f64) -> f32 {
    if before <= 0.0 || after <= 0.0 {
        return 0.0;
    }
    (10.0 * (after / before).log10()) as f32
}

/// How closely microphone audio in `range` follows the speakers: envelope
/// correlation at the best small offset (0 when it can't be measured).
pub fn echo_correlation(mic: &[f32], system: &[f32], range: &Range<usize>) -> f32 {
    let mic_env = envelope(mic, range.start, range.end);
    if mic_env.len() < 5 {
        return 0.0;
    }
    // The system channel over the range, widened by the offsets tried.
    let lead = ECHO_MAX_LEAD * ENV_FRAME;
    let from = range.start.saturating_sub(ECHO_MAX_TRAIL * ENV_FRAME);
    let sys_env = envelope(system, from, range.end.saturating_add(lead));
    // System frame index aligned with mic frame 0 at offset zero.
    let origin = (range.start - from) / ENV_FRAME;
    let mut best = 0.0f32;
    let mut sys = Vec::with_capacity(mic_env.len());
    for trail in -(ECHO_MAX_LEAD as isize)..=(ECHO_MAX_TRAIL as isize) {
        // The microphone trails the system channel by `trail` frames: its
        // frame `i` lines up with system frame `at + i`.
        let at = origin as isize - trail;
        // Near either end of the recording, the system channel has no frame
        // for some microphone frames: those are compared with silence, so a
        // sound the microphone has there (the user's own "yes" before the
        // echo) counts against the match. At least half the frames must
        // line up with system frames.
        let first = (-at).max(0) as usize;
        let end = mic_env
            .len()
            .min((sys_env.len() as isize - at).max(0) as usize);
        if end < first + mic_env.len().div_ceil(2).max(5) {
            continue;
        }
        sys.clear();
        sys.extend((0..mic_env.len()).map(|i| {
            usize::try_from(at + i as isize)
                .ok()
                .and_then(|j| sys_env.get(j))
                .copied()
                .unwrap_or(0.0)
        }));
        if let Some(r) = correlation(&mic_env, &sys) {
            best = best.max(r);
        }
    }
    best
}

/// Whether microphone `range` and system `other` could hold the same sound:
/// they overlap once the microphone's copy is allowed to trail or lead the
/// system channel as far as [`echo_correlation`] looks.
pub fn may_echo(range: &Range<usize>, other: &Range<usize>) -> bool {
    let widened = range.start.saturating_sub(ECHO_MAX_TRAIL * ENV_FRAME)
        ..range.end + ECHO_MAX_LEAD * ENV_FRAME;
    overlaps(&widened, other)
}

/// RMS per [`ENV_FRAME`] of `audio[from..to]` (clamped to the audio; a
/// partial last frame is left out).
fn envelope(audio: &[f32], from: usize, to: usize) -> Vec<f32> {
    let to = to.min(audio.len());
    if from >= to {
        return Vec::new();
    }
    audio[from..to]
        .chunks_exact(ENV_FRAME)
        .map(|frame| (frame.iter().map(|s| s * s).sum::<f32>() / ENV_FRAME as f32).sqrt())
        .collect()
}

/// Pearson correlation, or `None` when either side is flat (silence).
fn correlation(a: &[f32], b: &[f32]) -> Option<f32> {
    let n = a.len() as f32;
    let (mean_a, mean_b) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut cov, mut var_a, mut var_b) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - mean_a, y - mean_b);
        cov += dx * dy;
        var_a += dx * dx;
        var_b += dy * dy;
    }
    const FLAT: f32 = 1e-12;
    (var_a > FLAT && var_b > FLAT).then(|| cov / (var_a * var_b).sqrt())
}

/// The speech in a channel by loudness, for when Silero isn't used (VAD
/// switched off, or failed). Only a steady noise floor is left out: when
/// the channel's quietest frames aren't well below its loud ones (continuous
/// speech, or steady noise alone), or aren't steady (quiet speech), or
/// aren't in the loud ones' pauses or on both sides of them (a quiet sound
/// before a loud one), everything that isn't near-silence is kept, as VAD
/// off promises.
pub fn loud_stretches(track: &[f32]) -> Vec<Range<usize>> {
    let levels = envelope(track, 0, track.len());
    if levels.is_empty() {
        // Shorter than a frame: all of it, unless it is silence.
        return if track.iter().any(|&s| s != 0.0) {
            vec![0..track.len()]
        } else {
            Vec::new()
        };
    }
    // The floor is judged on what isn't silence (a capture's silent start,
    // or digital silence between sounds, would hide it).
    let mut sorted: Vec<f32> = levels
        .iter()
        .copied()
        .filter(|&level| level > LOUD_MIN_LEVEL)
        .collect();
    sorted.sort_by(f32::total_cmp);
    let threshold = match (
        sorted.get(sorted.len() / 10),
        sorted.get(sorted.len() * 9 / 10),
    ) {
        (Some(&quiet), Some(&loud)) => {
            let line = (quiet * LOUD_ABOVE_NOISE).min((quiet * loud).sqrt());
            // At least a tenth of the frames: all those at or under `quiet`.
            let under = &sorted[..sorted.partition_point(|&level| level <= line)];
            // A floor goes on under everything: it also shows in the louder
            // sounds' pauses, or on both sides of them. A quiet, steady
            // sound only before (or after) a loud one may be the user.
            let floor_in = |frames: &[f32]| {
                frames
                    .iter()
                    .filter(|&&level| level > LOUD_MIN_LEVEL && level <= line)
                    .count()
                    >= LOUD_GAP_FRAMES
            };
            let first_loud = levels.iter().position(|&level| level > line);
            let last_loud = levels.iter().rposition(|&level| level > line);
            let throughout = match (first_loud, last_loud) {
                (Some(first), Some(last)) => {
                    floor_in(&levels[first..last])
                        || (floor_in(&levels[..first]) && floor_in(&levels[last + 1..]))
                }
                _ => false,
            };
            let noise_floor = loud > quiet * LOUD_RANGE
                && under[under.len() * 9 / 10] <= under[under.len() / 10] * LOUD_STEADY
                && throughout;
            if noise_floor {
                line.max(LOUD_MIN_LEVEL)
            } else {
                LOUD_MIN_LEVEL
            }
        }
        _ => LOUD_MIN_LEVEL,
    };
    let mut runs: Vec<Range<usize>> = Vec::new();
    for (i, _) in levels.iter().enumerate().filter(|(_, &l)| l > threshold) {
        match runs.last_mut() {
            Some(run) if i <= run.end + LOUD_GAP_FRAMES => run.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs.into_iter()
        .map(|run| {
            let end = if run.end == levels.len() {
                track.len()
            } else {
                run.end * ENV_FRAME
            };
            run.start * ENV_FRAME..end
        })
        .collect()
}

/// Whether a microphone turn, transcribed as `me`, is the speakers' echo
/// after all (what the canceller let through, e.g. just after headphones
/// came off): it still sounds like them (`echo_likeness`, the cleaned
/// microphone's [`echo_correlation`] over the turn) and its words repeat,
/// in order, what they said around then (`them`). A reply that merely
/// shares words, or words repeated on headphones, is kept.
pub fn repeats_the_speakers(echo_likeness: f32, me: &str, them: &str) -> bool {
    if echo_likeness < ECHO_TEXT_CORRELATION {
        return false;
    }
    let (me, _) = words(me);
    if !(ECHO_TEXT_MIN_WORDS..=ECHO_TEXT_MAX_WORDS).contains(&me.len()) {
        return false;
    }
    let (them, clause_starts) = words(them);
    let (shared, span) = common_subsequence(&me, &them);
    // A negation added or left out makes it the user's answer, however many
    // other words it shares ("I do not agree ..." over "I do agree ...",
    // or the other way round). Theirs counts in the words repeated, and
    // before them in the same clause ("Never ever run the migration ...").
    let mut start = span.start;
    while start > 0 && !span.is_empty() && !clause_starts[start] {
        start -= 1;
    }
    shared as f32 >= ECHO_TEXT_SHARE * me.len() as f32
        && negations(&me) == negations(&them[start..span.end])
}

/// Words that turn a sentence around, besides "...n't" and "n'...": in
/// English and some other languages that put spaces between words. An
/// unlisted language only makes the backstop drop less.
const NEGATIONS: &[&str] = &[
    // English
    "not",
    "no",
    "never",
    "cannot",
    "nor",
    "neither",
    "nothing",
    "nobody",
    "none",
    // German
    "nicht",
    "kein",
    "keine",
    "keinen",
    "keinem",
    "keiner",
    "keines",
    "nie",
    "niemals",
    "nichts",
    // French
    "ne",
    "pas",
    "jamais",
    "rien",
    "aucun",
    "aucune",
    "non",
    // Spanish, Italian, Portuguese
    "nunca",
    "nada",
    "jamás",
    "ni",
    "tampoco",
    "ningún",
    "ninguna",
    "ninguno",
    "mai",
    "niente",
    "nessuno",
    "nessuna",
    "né",
    "não",
    "nem",
    "nenhum",
    "nenhuma",
    // Dutch, Scandinavian
    "niet",
    "geen",
    "nooit",
    "niets",
    "inte",
    "ikke",
    "ej",
    "aldrig",
    "aldri",
    "ingen",
    "inget",
    // Polish, Czech, Russian, Ukrainian
    "nigdy",
    "nikdy",
    "не",
    "нет",
    "ни",
    "никогда",
    "ничего",
    "ні",
    "ніколи",
    // Turkish, Hindi
    "değil",
    "hiç",
    "asla",
    "yok",
    "नहीं",
    "न",
    "मत",
];

fn is_negation(word: &str) -> bool {
    NEGATIONS.contains(&word) || word.ends_with("n't") || word.starts_with("n'")
}

fn negations(words: &[String]) -> usize {
    words.iter().filter(|word| is_negation(word)).count()
}

/// The longest common subsequence of `a` and `b` (`a` short: a turn's
/// words, at most [`ECHO_TEXT_MAX_WORDS`]): its length, and the stretch of
/// `b` it lies in.
fn common_subsequence(a: &[String], b: &[String]) -> (usize, Range<usize>) {
    let width = b.len() + 1;
    let mut table = vec![0u16; (a.len() + 1) * width];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            table[(i + 1) * width + j + 1] = if x == y {
                table[i * width + j] + 1
            } else {
                table[i * width + j + 1].max(table[(i + 1) * width + j])
            };
        }
    }
    // Back through the table for where in `b` the matches lie.
    let (mut i, mut j) = (a.len(), b.len());
    let (mut first, mut last) = (None, None);
    while i > 0 && j > 0 {
        if a[i - 1] == b[j - 1] {
            last.get_or_insert(j - 1);
            first = Some(j - 1);
            i -= 1;
            j -= 1;
        } else if table[(i - 1) * width + j] >= table[i * width + j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    let length = usize::from(table[a.len() * width + b.len()]);
    (length, first.zip(last).map_or(0..0, |(f, l)| f..l + 1))
}

/// `text`'s words, lowercased ("don't" and the like stay one word), and for
/// each whether it starts a clause: the first word, or one after . , ; : !
/// ? or a line break.
fn words(text: &str) -> (Vec<String>, Vec<bool>) {
    const APOSTROPHES: [char; 2] = ['\'', '\u{2019}'];
    let (mut words, mut clause_starts) = (Vec::new(), Vec::new());
    let (mut word, mut clause_break) = (String::new(), true);
    for c in text.chars().chain([' ']) {
        if c.is_alphanumeric() || APOSTROPHES.contains(&c) {
            word.push(c);
            continue;
        }
        let trimmed = word.trim_matches(APOSTROPHES);
        if !trimmed.is_empty() {
            words.push(trimmed.to_lowercase().replace('\u{2019}', "'"));
            clause_starts.push(clause_break);
            clause_break = false;
        }
        word.clear();
        if matches!(
            c,
            '.' | ',' | ';' | ':' | '!' | '?' | '\n' | '\u{3002}' | '\u{FF0C}'
        ) {
            clause_break = true;
        }
    }
    (words, clause_starts)
}

/// `text` on one line: its lines joined by spaces. Direct typing presses
/// Enter for a line break, which would send each "Me:"/"Them:" line on its
/// own in a chat app (or run it in a terminal).
pub fn one_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The silence between `before` and `after` (empty when they touch).
fn gap(before: &Range<usize>, after: &Range<usize>) -> Range<usize> {
    before.end..after.start.max(before.end)
}

/// Whether two sample ranges overlap in time.
pub fn overlaps(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// The transcript: the turns' texts in order, consecutive turns of one
/// source joined. With `labels`, each change of speaker is a line starting
/// "Me: " or "Them: "; without, everything is one run of text.
pub fn format_transcript(turns: &[(Source, String)], labels: bool) -> String {
    let mut runs: Vec<(Source, Vec<&str>)> = Vec::new();
    for (source, text) in turns {
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        match runs.last_mut() {
            Some((last, texts)) if last == source => texts.push(text),
            _ => runs.push((*source, vec![text])),
        }
    }
    if !labels {
        let texts: Vec<&str> = runs.iter().flat_map(|(_, texts)| texts.clone()).collect();
        return join_transcripts(&texts);
    }
    runs.iter()
        .map(|(source, texts)| format!("{}: {}", source.label(), join_transcripts(texts)))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(seconds: f64) -> usize {
        (seconds * RATE as f64) as usize
    }

    fn span(from: f64, to: f64) -> Range<usize> {
        s(from)..s(to)
    }

    #[test]
    fn turns_interleave_by_start_time() {
        let me = [span(0.0, 2.0), span(5.0, 6.0)];
        let them = [span(2.5, 4.5)];
        let turns = plan_turns(&me, &them);
        let order: Vec<Source> = turns.iter().map(|t| t.source).collect();
        assert_eq!(order, [Source::Me, Source::Them, Source::Me]);
        assert_eq!(turns[1].range, span(2.5, 4.5));
    }

    #[test]
    fn a_short_pause_keeps_one_turn_a_long_one_splits_it() {
        let me = [span(0.0, 1.0), span(2.0, 3.0), span(6.0, 7.0)];
        let turns = plan_turns(&me, &[]);
        assert_eq!(
            turns,
            vec![
                Turn {
                    source: Source::Me,
                    range: span(0.0, 3.0)
                },
                Turn {
                    source: Source::Me,
                    range: span(6.0, 7.0)
                },
            ]
        );
    }

    #[test]
    fn the_other_source_speaking_in_a_pause_ends_the_turn() {
        // Back-and-forth with short gaps: each reply is its own turn.
        let me = [span(0.0, 1.0), span(1.6, 2.5)];
        let them = [span(1.1, 1.5)];
        let order: Vec<Source> = plan_turns(&me, &them).iter().map(|t| t.source).collect();
        assert_eq!(order, [Source::Me, Source::Them, Source::Me]);
    }

    #[test]
    fn overlapping_speech_keeps_both_voices() {
        // Them talks over the middle of one long microphone segment.
        let me = [span(0.0, 10.0)];
        let them = [span(3.0, 5.0)];
        let turns = plan_turns(&me, &them);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].source, Source::Me);
        assert_eq!(turns[1].source, Source::Them);
    }

    #[test]
    fn clips_are_padded_and_never_too_short() {
        let track: Vec<f32> = (0..s(10.0)).map(|i| i as f32).collect();
        let clip_1 = clip(&track, &span(2.0, 6.0));
        assert_eq!(clip_1.len(), s(4.0) + 2 * PAD);
        assert_eq!(clip_1[0], (s(2.0) - PAD) as f32);
        // At the edges, padding stops at the track; short clips get silence.
        let short = clip(&track, &(0..s(0.3)));
        assert_eq!(short.len(), MIN_CLIP);
        assert_eq!(short[0], 0.0);
        assert!(short[s(0.3) + PAD..].iter().all(|&x| x == 0.0));
        let end = clip(&track, &span(9.5, 10.0));
        assert_eq!(end.last(), Some(&0.0), "padded with silence past the end");
        for (range, clip) in [
            (span(2.0, 6.0), clip_1),
            (0..s(0.3), short),
            (span(9.5, 10.0), end),
        ] {
            assert_eq!(clip_len(&track, &range), clip.len());
        }
    }

    /// Speech-like noise: bursts with a loudness envelope of its own (its
    /// syllable and phrase rates depend on `seed`).
    fn bursts(seconds: f64, seed: u32) -> Vec<f32> {
        let mut state = seed;
        let syllable_rate = 3.0 + seed as f32 * 0.37;
        let phrase_rate = 0.9 + seed as f32 * 0.11;
        (0..s(seconds))
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                let t = i as f32 / RATE as f32;
                let envelope = ((t * syllable_rate).sin() * (t * phrase_rate).cos()).abs();
                noise * envelope
            })
            .collect()
    }

    /// Like [`bursts`], but at an uneven pace, as people talk: syllables of
    /// 80 to 320 ms, gaps of up to 240 ms, now and then a pause of up to a
    /// second.
    fn talk(seconds: f64, seed: u32) -> Vec<f32> {
        let mut state = seed;
        let mut random = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut audio = Vec::with_capacity(s(seconds));
        while audio.len() < s(seconds) {
            let syllable = s(0.08 + 0.24 * f64::from(random()));
            let loudness = 0.5 + random();
            for i in 0..syllable {
                let shape = (std::f32::consts::PI * i as f32 / syllable as f32).sin();
                audio.push((random() - 0.5) * shape * loudness);
            }
            let gap = if random() < 0.15 {
                0.3 + 0.7 * random()
            } else {
                0.24 * random()
            };
            audio.extend(std::iter::repeat_n(0.0, s(f64::from(gap))));
        }
        audio.truncate(s(seconds));
        audio
    }

    /// Voiced speech, roughly: a pulse train at a wandering pitch around
    /// `pitch` Hz through two formants that move with each syllable, now
    /// and then a pause.
    fn voiced(seconds: f64, seed: u32, pitch: f32) -> Vec<f32> {
        let mut state = seed;
        let mut random = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let resonator = |f: f32, bandwidth: f32| {
            let r = (-std::f32::consts::PI * bandwidth / RATE as f32).exp();
            (
                2.0 * r * (std::f32::consts::TAU * f / RATE as f32).cos(),
                -r * r,
            )
        };
        let (mut phase, mut f0, mut level, mut target, mut hold) = (0.0f32, pitch, 0.0, 0.0, 0);
        let (mut first, mut second) = (resonator(600.0, 120.0), resonator(1500.0, 150.0));
        let (mut y, mut z) = ([0.0f32; 2], [0.0f32; 2]);
        (0..s(seconds))
            .map(|_| {
                if hold == 0 {
                    target = if random() < 0.75 { 0.5 + random() } else { 0.0 };
                    hold = s(0.08 + 0.25 * f64::from(random()));
                    first = resonator(300.0 + 600.0 * random(), 120.0);
                    second = resonator(900.0 + 1600.0 * random(), 150.0);
                }
                hold -= 1;
                level += (target - level) * 0.003;
                f0 += (pitch * (0.8 + 0.4 * random()) - f0) * 0.0005;
                phase += f0 / RATE as f32;
                let pulse = if phase >= 1.0 {
                    phase -= 1.0;
                    1.0
                } else {
                    0.0
                };
                let source = pulse + 0.05 * (random() - 0.5);
                let out = source + first.0 * y[0] + first.1 * y[1];
                y = [out, y[0]];
                let out = out + second.0 * z[0] + second.1 * z[1];
                z = [out, z[0]];
                out * level * 0.05
            })
            .collect()
    }

    /// What a room makes of the speakers: `system` `delay` seconds later at
    /// `gain`, with a fainter reflection 25 ms after that.
    fn echo_of(system: &[f32], delay: f64, gain: f32) -> Vec<f32> {
        let (direct, reflection) = (s(delay), s(delay + 0.025));
        (0..system.len())
            .map(|i| {
                let at = |d: usize| if i >= d { system[i - d] } else { 0.0 };
                (at(direct) + 0.4 * at(reflection)) * gain
            })
            .collect()
    }

    /// The sum of `tracks`, plus a little hiss: what a microphone hears.
    fn microphone(tracks: &[&[f32]]) -> Vec<f32> {
        let len = tracks[0].len();
        let hiss = bursts(len as f64 / RATE as f64, 99);
        (0..len)
            .map(|i| tracks.iter().map(|t| t[i]).sum::<f32>() + hiss[i] * 0.002)
            .collect()
    }

    /// Mean power of `audio[range]` in dB.
    fn level_db(audio: &[f32], range: Range<usize>) -> f32 {
        (10.0 * power(&audio[range]).max(1e-20).log10()) as f32
    }

    fn louder(audio: &[f32], gain: f32) -> Vec<f32> {
        audio.iter().map(|x| x * gain).collect()
    }

    /// `audio` over `range`, silence elsewhere.
    fn only(audio: &[f32], range: Range<usize>) -> Vec<f32> {
        (0..audio.len())
            .map(|i| if range.contains(&i) { audio[i] } else { 0.0 })
            .collect()
    }

    /// Steady white noise at `rms`.
    fn noise(seconds: f64, seed: u32, rms: f32) -> Vec<f32> {
        let mut state = seed;
        (0..s(seconds))
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * rms * 12f32.sqrt()
            })
            .collect()
    }

    /// The microphone after [`cancel_echo`], and what it did.
    fn cancel(mic: &[f32], system: &[f32]) -> (EchoCancelling, Vec<f32>) {
        let mut cleaned = mic.to_vec();
        let done = cancel_echo(&mut cleaned, system, &|| false).expect("not cancelled");
        (done, cleaned)
    }

    /// The microphone after [`cancel_echo`], which must have found echo.
    fn cancelled(mic: &[f32], system: &[f32]) -> Vec<f32> {
        let (done, cleaned) = cancel(mic, system);
        assert_eq!(done, EchoCancelling::Done);
        cleaned
    }

    /// [`cancel_echo`] must find no echo and leave the microphone alone.
    fn assert_no_echo(mic: &[f32], system: &[f32]) {
        let (done, cleaned) = cancel(mic, system);
        assert_eq!(done, EchoCancelling::NoEcho);
        assert!(cleaned == mic, "the microphone was changed");
    }

    /// How far `after` is below `before`, in dB, over each `step` seconds
    /// from `from` to `to`.
    fn drops(before: &[f32], after: &[f32], from: f64, to: f64, step: f64) -> Vec<f32> {
        let mut drops = Vec::new();
        let mut at = from;
        while at + step <= to + 1e-9 {
            let range = span(at, at + step);
            drops.push(level_db(before, range.clone()) - level_db(after, range));
            at += step;
        }
        drops
    }

    /// `played` for `length` seconds at the start of every second.
    fn every_second(played: &[f32], length: f64) -> Vec<f32> {
        (0..played.len())
            .map(|i| if i % RATE < s(length) { played[i] } else { 0.0 })
            .collect()
    }

    #[test]
    fn the_speakers_echo_is_cancelled() {
        let system = bursts(8.0, 7);
        let echo = echo_of(&system, 0.06, 0.3);
        let mic = microphone(&[&echo]);
        let cleaned = cancelled(&mic, &system);
        // From the start: the canceller adapted first.
        let removed = drops(&mic, &cleaned, 0.0, 8.0, 1.0);
        println!("echo down per second: {removed:.1?}");
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
        // A short take, with less to adapt on.
        let short = microphone(&[&echo[..s(2.0)]]);
        let removed = drops(&short, &cancelled(&short, &system[..s(2.0)]), 0.0, 2.0, 0.5);
        assert!(removed.iter().all(|&r| r > 15.0), "short take {removed:?}");
        // The microphone's gain doubling halfway (an AGC step).
        let stepped: Vec<f32> = (0..echo.len())
            .map(|i| if i < s(4.0) { echo[i] } else { echo[i] * 2.0 })
            .collect();
        let mic = microphone(&[&stepped]);
        let removed = drops(&mic, &cancelled(&mic, &system), 4.5, 8.0, 0.5);
        assert!(
            removed.iter().all(|&r| r > 15.0),
            "after a gain step {removed:?}"
        );
    }

    #[test]
    fn talking_over_the_speakers_keeps_the_voice() {
        // Both talking throughout, from the first second.
        let system = bursts(8.0, 7);
        let voice = louder(&bursts(8.0, 3), 0.5);
        let mic = microphone(&[&echo_of(&system, 0.06, 0.3), &voice]);
        let cleaned = cancelled(&mic, &system);
        // The voice is still there, at about its level, and the cleaned
        // microphone follows it rather than the speakers.
        let lost = drops(&voice, &cleaned, 0.0, 8.0, 1.0);
        let follows = echo_correlation(&cleaned, &voice, &span(0.5, 7.5));
        println!("voice down per second {lost:.1?}, follows it at {follows:.2}");
        assert!(lost.iter().all(|&l| l < 9.0), "{lost:?}");
        assert!(level_db(&voice, span(0.0, 8.0)) - level_db(&cleaned, span(0.0, 8.0)) < 6.0);
        assert!(follows > 0.8, "follows the voice at {follows:.2}");
        // An echo 300 ms late, 12 dB down, the user starting half a second
        // after the speakers: the voice from its first word, and the echo
        // under it. (AEC3's suppressor still dips the voice where both
        // talk, by up to about 11 dB in a half second, as with a 60 ms
        // path; whether that garbles words is for real speech to show.)
        let late = only(&voice, span(0.5, 8.0));
        let echo = echo_of(&system, 0.3, 0.25);
        // The echo's two paths (see `echo_of`), each of which the canceller
        // may take out by a different amount.
        let paths = [delayed(&system, 0.3, 0.25), delayed(&system, 0.325, 0.1)];
        let echo_left_by_second = |cleaned: &[f32], voice: &[f32]| -> Vec<f32> {
            (0..7)
                .map(|k| {
                    let range = span(0.5 + k as f64, 1.5 + k as f64);
                    let paths = paths.each_ref().map(|p| &p[range.clone()]);
                    echo_left_db(
                        &cleaned[range.clone()],
                        &voice[range.clone()],
                        &paths,
                        &echo[range],
                    )
                })
                .collect()
        };
        // (The measure sees a path left in: here the reflection, -8 dB.)
        let reflection_left = microphone(&[&late, &paths[1]]);
        let left = echo_left_by_second(&reflection_left, &late);
        assert!(left.iter().all(|&e| e > -10.0), "{left:?}");
        let mic = microphone(&[&echo, &late]);
        let cleaned = cancelled(&mic, &system);
        let lost = drops(&late, &cleaned, 0.5, 7.5, 1.0);
        let follows = echo_correlation(&cleaned, &late, &span(0.5, 7.5));
        let echo_left = echo_left_by_second(&cleaned, &late);
        println!(
            "late echo: voice down per second {lost:.1?}, follows it at {follows:.2}, echo left {echo_left:.1?} dB"
        );
        assert!(lost.iter().all(|&l| l < 9.0), "late echo: {lost:?}");
        assert!(
            follows > 0.8,
            "late echo: follows the voice at {follows:.2}"
        );
        assert!(
            echo_left.iter().all(|&e| e < -14.0),
            "late echo: {echo_left:?}"
        );
    }

    /// `audio` `seconds` later, at `gain`.
    fn delayed(audio: &[f32], seconds: f64, gain: f32) -> Vec<f32> {
        let by = s(seconds);
        (0..audio.len())
            .map(|i| if i >= by { audio[i - by] * gain } else { 0.0 })
            .collect()
    }

    /// The power of the echo left in `cleaned` against that of `echo`, in
    /// dB (0 dB: all of it). `cleaned` is fitted (least squares) as a mix of
    /// `voice` and each of the echo's `paths` (which add up to `echo`), and
    /// what is left is the fitted paths' sum.
    fn echo_left_db(cleaned: &[f32], voice: &[f32], paths: &[&[f32]], echo: &[f32]) -> f32 {
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum::<f64>()
        };
        let basis: Vec<&[f32]> = std::iter::once(voice)
            .chain(paths.iter().copied())
            .collect();
        let n = basis.len();
        // The normal equations, solved by Gaussian elimination.
        let mut rows: Vec<Vec<f64>> = basis
            .iter()
            .map(|x| {
                let mut row: Vec<f64> = basis.iter().map(|y| dot(x, y)).collect();
                row.push(dot(x, cleaned));
                row
            })
            .collect();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&a, &b| rows[a][col].abs().total_cmp(&rows[b][col].abs()))
                .unwrap();
            rows.swap(col, pivot);
            for row in 0..n {
                if row != col {
                    let factor = rows[row][col] / rows[col][col];
                    for k in col..=n {
                        rows[row][k] -= factor * rows[col][k];
                    }
                }
            }
        }
        let weights: Vec<f64> = (0..n).map(|i| rows[i][n] / rows[i][i]).collect();
        let left: f64 = (0..echo.len())
            .map(|t| {
                (1..n)
                    .map(|k| weights[k] * f64::from(basis[k][t]))
                    .sum::<f64>()
                    .powi(2)
            })
            .sum();
        let all: f64 = echo.iter().map(|&x| f64::from(x).powi(2)).sum();
        (10.0 * (left / all).max(1e-12).log10()) as f32
    }

    #[test]
    fn without_echo_the_microphone_is_left_alone() {
        let voice = louder(&bursts(8.0, 3), 0.5);
        // Nothing played, or only a faint hiss.
        let system = bursts(8.0, 7);
        for played in [vec![0.0; voice.len()], louder(&system, 1e-4)] {
            let mut mic = voice.clone();
            let done = cancel_echo(&mut mic, &played, &|| false);
            assert_eq!(done, Some(EchoCancelling::NothingPlayed));
            assert_eq!(mic, voice);
        }
        // Headphones: the speakers play but the microphone hears only the
        // user, in a long take or a short one, loud or quiet, under loud or
        // quiet playback.
        let mic = microphone(&[&voice]);
        for seconds in [8.0, 3.0, 1.5] {
            assert_no_echo(&mic[..s(seconds)], &system[..s(seconds)]);
        }
        let quietly = louder(&bursts(8.0, 3), 0.005);
        assert_no_echo(&quietly, &system);
        assert_no_echo(&quietly, &louder(&system, 0.01));
        // Takes too short to loop: the canceller can't learn to predict the
        // user's sounds from going round them.
        for seconds in [0.02, 0.1, 0.5] {
            assert_no_echo(&noise(seconds, 5, 0.1), &noise(seconds, 9, 0.1));
        }
    }

    #[test]
    fn echo_after_a_stretch_of_both_talking_is_still_found() {
        // Both talk for the first 13 s, then only the speakers: the canceller
        // finds the echo where it is clear, and cancels it all through.
        let system = bursts(30.0, 7);
        let voice = only(&louder(&bursts(30.0, 3), 0.5), span(0.0, 13.0));
        let echo = echo_of(&system, 0.06, 0.1);
        let mic = microphone(&[&echo, &voice]);
        let cleaned = cancelled(&mic, &system);
        let removed = drops(&mic, &cleaned, 14.0, 30.0, 1.0);
        let lost = drops(&voice, &cleaned, 0.0, 13.0, 1.0);
        println!("after both talking: echo down {removed:.1?}, voice down {lost:.1?}");
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
        assert!(lost.iter().all(|&l| l < 9.0), "{lost:?}");
        // On headphones at first, on speakers from 15 s.
        let mic = microphone(&[&only(&echo, span(15.0, 30.0)), &voice]);
        let cleaned = cancelled(&mic, &system);
        let removed = drops(&mic, &cleaned, 16.0, 30.0, 1.0);
        let lost = drops(&voice, &cleaned, 0.0, 13.0, 1.0);
        println!("speakers later: echo down {removed:.1?}, voice down {lost:.1?}");
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
        assert!(lost.iter().all(|&l| l < 9.0), "{lost:?}");
    }

    #[test]
    fn echo_under_a_voice_talking_all_through_is_cancelled_there_too() {
        // The speakers alone for 12 s, then the user talking over them to
        // the end, their echo 24 dB under the voice: there the copy shows
        // less clearly (a block's peak between PATH_NEAR and 30), but it is
        // there, and taken out.
        let system = bursts(36.0, 7);
        let voice = only(&louder(&bursts(36.0, 3), 0.5), span(12.0, 36.0));
        let echo = echo_of(&system, 0.06, 0.02);
        let paths = [delayed(&system, 0.06, 0.02), delayed(&system, 0.085, 0.008)];
        let mic = microphone(&[&echo, &voice]);
        let talking: Vec<f32> = compare(&mic, &system)
            .iter()
            .filter(|block| block.span.start >= s(12.0))
            .map(|block| block.path.ratio)
            .collect();
        println!("peaks while talking: {talking:.1?}");
        assert!(talking.iter().all(|&r| r > PATH_NEAR), "{talking:?}");
        assert!(talking.iter().any(|&r| r < 30.0), "{talking:?}");
        let cleaned = cancelled(&mic, &system);
        let left: Vec<f32> = (0..11)
            .map(|k| {
                let range = span(13.0 + 2.0 * k as f64, 15.0 + 2.0 * k as f64);
                let paths = paths.each_ref().map(|p| &p[range.clone()]);
                echo_left_db(
                    &cleaned[range.clone()],
                    &voice[range.clone()],
                    &paths,
                    &echo[range],
                )
            })
            .collect();
        let lost = drops(&voice, &cleaned, 12.0, 36.0, 2.0);
        println!("echo left {left:.1?} dB, voice down {lost:.1?}");
        assert!(left.iter().all(|&e| e < -10.0), "{left:?}");
    }

    #[test]
    fn switching_between_headphones_and_speakers_mid_take() {
        // Headphones then speakers from 15 s, or speakers then headphones
        // (plugged in) from 15 s; the user talking on headphones about as
        // loud as the speakers' echo was. The echo goes, and the voice
        // stays, though the canceller, having learned the speakers' echo,
        // still treats it a little as if they could be heard near the
        // switch. Further from it than a block (about 6 s) and the echo's
        // tail, the microphone is left exactly as it was.
        let system = bursts(30.0, 7);
        let echo = echo_of(&system, 0.06, 0.1);
        let user = louder(&talk(30.0, 3), 0.1);
        for (talking, speakers, untouched, label) in [
            (
                span(0.0, 13.0),
                span(15.0, 30.0),
                span(0.0, 7.5),
                "headphones first",
            ),
            (
                span(17.0, 30.0),
                span(0.0, 15.0),
                span(23.0, 30.0),
                "speakers first",
            ),
        ] {
            let voice = only(&user, talking.clone());
            let mic = microphone(&[&only(&echo, speakers.clone()), &voice]);
            let cleaned = cancelled(&mic, &system);
            assert!(
                cleaned[untouched.clone()] == mic[untouched],
                "{label}: the headphone stretch was changed"
            );
            let seconds =
                |range: &Range<usize>| (range.start / RATE) as f64..(range.end / RATE) as f64;
            let (talk, play) = (seconds(&talking), seconds(&speakers));
            let lost = level_db(&mic, talking.clone()) - level_db(&cleaned, talking.clone());
            let worst = drops(&mic, &cleaned, talk.start, talk.end, 1.0)
                .into_iter()
                .fold(0.0f32, f32::max);
            let removed = drops(&mic, &cleaned, play.start + 1.0, play.end, 1.0);
            println!(
                "{label}: voice down {lost:.1} (worst second {worst:.1}), echo down {removed:.1?}"
            );
            assert!(lost < 4.0 && worst < 12.0, "{label}: {lost:.1}, {worst:.1}");
            assert!(removed.iter().all(|&r| r > 15.0), "{label}: {removed:?}");
        }
    }

    #[test]
    fn faint_echo_is_found_too() {
        // The speakers playing most of every second, heard 46 dB down over
        // a little room hiss, and the user talking from 6 to 9 s: cancelled
        // down to the hiss.
        let system = every_second(&bursts(12.0, 7), 0.7);
        let echo = echo_of(&system, 0.06, 0.005);
        let voice = only(&louder(&bursts(12.0, 3), 0.3), span(6.0, 9.0));
        let mic = microphone(&[&echo, &voice]);
        let cleaned = cancelled(&mic, &system);
        let hiss_only = microphone(&[&voice]);
        let removed = drops(&mic, &cleaned, 0.0, 6.0, 1.0);
        let above_hiss = drops(&cleaned, &hiss_only, 0.0, 6.0, 1.0);
        println!("faint echo down {removed:.1?}, then above the hiss by {above_hiss:.1?}");
        assert!(removed.iter().all(|&r| r > 8.0), "{removed:?}");
        assert!(above_hiss.iter().all(|&r| r < 3.0), "{above_hiss:?}");
        // With nothing else on the microphone, where it converges the
        // canceller's filter only once.
        let bare: Vec<f32> = echo.iter().zip(&voice).map(|(e, v)| e + v).collect();
        let removed = drops(&bare, &cancelled(&bare, &system), 0.0, 6.0, 1.0);
        println!("faint echo alone down {removed:.1?}");
        assert!(removed.iter().all(|&r| r > 8.0), "alone: {removed:?}");
        // The speakers also played quietly (about -26 dBFS): their echo is
        // about -71 dBFS on the microphone, alone or over a fainter hiss.
        // (AEC3 counts its filter converged only on a microphone above
        // about -56 dBFS, 50 on the 16-bit scale.)
        let system = louder(&system, 0.35);
        let echo = echo_of(&system, 0.06, 0.005);
        let hiss = noise(12.0, 9, 1e-4);
        for (label, mic) in [
            ("alone", echo.clone()),
            (
                "over hiss",
                echo.iter().zip(&hiss).map(|(e, h)| e + h).collect(),
            ),
        ] {
            println!(
                "quiet echo {label}: {:.1} dBFS",
                level_db(&mic, span(0.0, 12.0))
            );
            let removed = drops(&mic, &cancelled(&mic, &system), 0.0, 6.0, 1.0);
            println!("quiet echo {label} down {removed:.1?}");
            assert!(removed.iter().all(|&r| r > 8.0), "{label}: {removed:?}");
        }
        // A word said loudly into it (peaks up to 0.8) for 0.6 s: the
        // microphone is turned up no further than its loudest sound
        // allows, or the canceller would clip the word.
        let word = only(&louder(&bursts(12.0, 5), 1.6), span(6.0, 6.6));
        let mic: Vec<f32> = echo.iter().zip(&word).map(|(e, w)| e + w).collect();
        let (_, cleaned) = cancel(&mic, &system);
        let lost = drops(&mic, &cleaned, 6.0, 6.6, 0.6);
        println!("a loud word lost {lost:.2?} dB");
        assert!(lost.iter().all(|&l| l.abs() < 1.0), "{lost:?}");
    }

    #[test]
    fn short_sounds_now_and_then() {
        let played = bursts(10.0, 7);
        let voice = louder(&bursts(10.0, 3), 0.5);
        // On headphones: a notification or a click every second while the
        // user talks. Too little to adapt on, but no echo either.
        for length in [0.01, 0.02, 0.05] {
            assert_no_echo(&microphone(&[&voice]), &every_second(&played, length));
        }
        // On speakers, echoed up to 300 ms late: cancelled.
        let system = every_second(&played, 0.05);
        let echo = microphone(&[&echo_of(&system, 0.3, 0.3)]);
        let removed = drops(&echo, &cancelled(&echo, &system), 0.0, 10.0, 1.0);
        println!("sparse late echo: down {removed:.1?}");
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
    }

    #[test]
    fn a_notification_then_playback_much_later() {
        // A short sound early on, then playback from 25 s while the user
        // talks: on headphones nothing is touched, on speakers the echo of
        // the playback goes.
        let played = bursts(34.0, 7);
        let system: Vec<f32> = (0..played.len())
            .map(|i| {
                let notification = span(0.5, 0.8).contains(&i);
                if notification || i >= s(25.0) {
                    played[i]
                } else {
                    0.0
                }
            })
            .collect();
        let voice = only(&louder(&bursts(34.0, 3), 0.5), span(24.0, 34.0));
        assert_no_echo(&microphone(&[&voice]), &system);
        let echo = microphone(&[&echo_of(&system, 0.06, 0.3)]);
        let removed = drops(&echo, &cancelled(&echo, &system), 25.0, 34.0, 1.0);
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
    }

    #[test]
    fn the_cleaned_microphone_stays_aligned_to_the_end() {
        // The canceller's own delay is taken out: what is left of the voice
        // over the echo lines up with the voice.
        let system = noise(4.0, 9, 0.1);
        let echo = echo_of(&system, 0.06, 0.3);
        let voice = only(&noise(4.0, 5, 0.1), span(1.0, 4.0));
        let mic: Vec<f32> = echo.iter().zip(&voice).map(|(e, v)| e + v).collect();
        let cleaned = cancelled(&mic, &system);
        let product = |lag: usize| -> f64 {
            (s(1.0)..s(3.0))
                .map(|i| f64::from(voice[i]) * f64::from(cleaned[i + lag]))
                .sum()
        };
        let best = (0..300).max_by(|&a, &b| product(a).total_cmp(&product(b)));
        assert_eq!(best, Some(0));
        // The voice is there up to the last sample, and echo up to the last
        // sample is cancelled up to the last sample.
        let end = echo.len() - AEC_LATENCY..echo.len();
        let lost = level_db(&voice, end.clone()) - level_db(&cleaned, end.clone());
        assert!(lost < 6.0, "voice down {lost:.1} dB in the last samples");
        let removed = level_db(&echo, end.clone()) - level_db(&cancelled(&echo, &system), end);
        assert!(
            removed > 15.0,
            "echo down {removed:.1} dB in the last samples"
        );
    }

    #[test]
    fn quiet_playback_is_handled_like_loud_playback() {
        // Played at -55 dBFS or so, but loud in the room: the echo goes,
        // and the user talking over it keeps their voice.
        let system = louder(&bursts(8.0, 7), 0.01);
        let echo = echo_of(&system, 0.06, 0.5);
        let removed = drops(&echo, &cancelled(&echo, &system), 0.0, 8.0, 1.0);
        println!("quiet playback: echo down {removed:.1?}");
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
        let voice = only(&louder(&bursts(8.0, 3), 0.02), span(2.0, 6.0));
        let cleaned = cancelled(&microphone(&[&voice, &echo]), &system);
        let lost = drops(&voice, &cleaned, 2.0, 6.0, 1.0);
        println!("quiet playback, talking over it: voice down {lost:.1?}");
        assert!(lost.iter().all(|&l| l < 6.0), "{lost:?}");
    }

    #[test]
    fn cancelling_echo_stops_on_a_cancel() {
        let system = bursts(2.0, 7);
        let mut mic = microphone(&[&echo_of(&system, 0.06, 0.3)]);
        assert_eq!(cancel_echo(&mut mic, &system, &|| true), None);
    }

    #[test]
    fn a_late_or_early_copy_of_the_speakers_is_found() {
        let system = bursts(4.0, 7);
        let range = span(0.5, 3.5);
        // The microphone 250 ms behind the system channel, or (the system
        // channel queued behind) 150 ms ahead of it.
        let late = microphone(&[&echo_of(&system, 0.25, 0.2)]);
        assert!(echo_correlation(&late, &system, &range) > 0.9);
        let early: Vec<f32> = system[s(0.15)..]
            .iter()
            .copied()
            .chain(std::iter::repeat_n(0.0, s(0.15)))
            .collect();
        let early = microphone(&[&louder(&early, 0.2)]);
        assert!(echo_correlation(&early, &system, &range) > 0.9);
        // Also right at either end of the recording, where only part of the
        // other channel lines up.
        assert!(
            echo_correlation(&late, &system, &span(0.0, 1.5)) > 0.9,
            "late, at the start"
        );
        assert!(
            echo_correlation(&early, &system, &span(2.5, 4.0)) > 0.9,
            "early, at the end"
        );
        // But the user's own short reply there, just before the late echo
        // or just after the early one, where the system channel has nothing
        // to explain it: that turn isn't only their echo (its text could
        // still be mostly theirs: "Yes, we shipped ...").
        let reply = louder(&bursts(4.0, 3), 0.5);
        let late = microphone(&[&echo_of(&system, 0.3, 0.1), &only(&reply, span(0.0, 0.25))]);
        let r = echo_correlation(&late, &system, &span(0.0, 3.5));
        assert!(
            r < ECHO_TEXT_CORRELATION,
            "a reply, then the late echo: {r:.2}"
        );
        let early = microphone(&[&early, &only(&noise(4.0, 11, 0.1), span(3.85, 4.0))]);
        let r = echo_correlation(&early, &system, &span(1.0, 4.0));
        assert!(
            r < ECHO_TEXT_CORRELATION,
            "the early echo, then a reply: {r:.2}"
        );
        // Someone else's speech doesn't follow the speakers.
        let voice = microphone(&[&bursts(4.0, 3)]);
        assert!(echo_correlation(&voice, &system, &range) < ECHO_TEXT_CORRELATION);
        // Short turns around the speakers' are compared with them.
        let theirs = span(1.0, 2.0);
        assert!(may_echo(&span(2.25, 2.6), &theirs), "250 ms after");
        assert!(may_echo(&span(0.7, 0.85), &theirs), "150 ms before");
        assert!(!may_echo(&span(2.4, 3.0), &theirs));
        assert!(!may_echo(&span(0.5, 0.75), &theirs));
    }

    #[test]
    fn speech_either_side_of_their_turn_stays_apart() {
        // The user's two stretches around a quiet patch while the speakers
        // kept talking: joined, the patch (and whatever echo the canceller
        // left there) would be transcribed with them.
        let me = [span(1.0, 1.5), span(2.0, 2.5)];
        let them = [span(0.5, 3.0)];
        let turns = plan_turns(&me, &them);
        assert_eq!(turns.len(), 3, "{turns:?}");
        assert_eq!(turns[2].range, span(2.0, 2.5));
    }

    #[test]
    fn only_speech_that_sounds_and_reads_like_the_speakers_is_their_echo() {
        let them = "The speakers say orange grape today.";
        assert!(repeats_the_speakers(
            0.9,
            "the speakers say orange grape",
            them
        ));
        // One word in ten misheard still repeats them.
        let said = "we shipped the new build to every customer on friday morning";
        let heard = "we shipped the new build to every customer on friday mourning";
        assert!(repeats_the_speakers(0.9, heard, said));
        // Sounding unlike the speakers (headphones): kept, whatever the words.
        assert!(!repeats_the_speakers(
            0.3,
            "the speakers say orange grape",
            them
        ));
        // Too few words, other words, or the same words in another order.
        for reply in [
            "orange grape",
            "I think we should ship it",
            "grape orange say speakers the",
        ] {
            assert!(!repeats_the_speakers(0.9, reply, them), "{reply}");
        }
        // Sharing most words isn't enough: a negation added or left out is
        // the user's answer, however long, but an echo of one isn't.
        for (me, them) in [
            (
                "I do not agree with the proposed plan",
                "I do agree with the proposed plan",
            ),
            (
                "I do not agree with the proposed plan for next week",
                "I do agree with the proposed plan for next week",
            ),
            (
                "I do not agree with the proposed plan for next week",
                "No, I do agree with the proposed plan for next week",
            ),
            (
                "I do agree with the proposed plan for next week",
                "I do not agree with the proposed plan for next week",
            ),
            (
                "We don't ship the new build to every customer on Friday",
                "We ship the new build to every customer on Friday",
            ),
            (
                "We ship the new build to every customer on Friday",
                "We don\u{2019}t ship the new build to every customer on Friday",
            ),
        ] {
            assert!(!repeats_the_speakers(0.9, me, them), "{me} / {them}");
            assert!(repeats_the_speakers(0.9, me, me), "{me}");
        }
        // A "t" on its own is no negation.
        assert!(repeats_the_speakers(
            0.9,
            "we shipped the new t shirt to every customer on friday morning",
            "we shipped the new tee shirt to every customer on friday morning"
        ));
        // A negation leading the repeated words in the same clause does
        // count, and other languages' negations too.
        assert!(!repeats_the_speakers(
            0.9,
            "Run the migration against the production database",
            "Never run the migration against the production database"
        ));
        assert!(!repeats_the_speakers(
            0.9,
            "Run the migration against the production database",
            "Never ever run the migration against the production database"
        ));
        assert!(!repeats_the_speakers(
            0.9,
            "Ich stimme dem vorgeschlagenen Plan für die kommende Woche nicht zu",
            "Ich stimme dem vorgeschlagenen Plan für die kommende Woche zu"
        ));
        // Their negation outside what was repeated doesn't count.
        assert!(repeats_the_speakers(
            0.9,
            "the speakers say orange grape",
            "No. The speakers say orange grape today."
        ));
        // Long turns aren't matched word by word.
        let long = "word ".repeat(ECHO_TEXT_MAX_WORDS + 1);
        assert!(!repeats_the_speakers(0.9, &long, &long));
    }

    #[test]
    fn loudness_finds_quiet_speech_but_not_the_noise_floor() {
        let hiss = bursts(4.0, 99);
        let track: Vec<f32> = (0..s(4.0))
            .map(|i| {
                let voice = if (s(1.0)..s(2.0)).contains(&i) {
                    (i as f32 * 0.07).sin() * 0.02
                } else {
                    0.0
                };
                hiss[i] * 0.0005 + voice
            })
            .collect();
        let found = loud_stretches(&track);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].start <= s(1.0) && found[0].end >= s(2.0) - ENV_FRAME);
        assert!(found[0].start + ENV_FRAME >= s(1.0) && found[0].end <= s(2.0) + ENV_FRAME);
        assert!(loud_stretches(&vec![0.0; s(1.0)]).is_empty());
    }

    #[test]
    fn loudness_keeps_continuous_speech_whole() {
        // Speech throughout, its level wandering between about 0.01 and
        // 0.025 RMS: no part of it is a noise floor.
        let track: Vec<f32> = (0..s(4.0))
            .map(|i| {
                let t = i as f32 / RATE as f32;
                (i as f32 * 0.07).sin() * (0.025 + 0.01 * (t * 2.0).sin())
            })
            .collect();
        assert_eq!(loud_stretches(&track), vec![0..track.len()]);
    }

    #[test]
    fn loudness_leaves_out_a_moderate_noise_floor() {
        // A fan at 0.002 RMS throughout, speech at about 0.01 RMS (14 dB
        // above it) for one second: the fan alone isn't speech.
        let fan = noise(4.0, 13, 0.002);
        let track: Vec<f32> = (0..s(4.0))
            .map(|i| {
                let voice = if span(1.0, 2.0).contains(&i) {
                    (i as f32 * 0.07).sin() * 0.014
                } else {
                    0.0
                };
                fan[i] + voice
            })
            .collect();
        let found = loud_stretches(&track);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].start + ENV_FRAME >= s(1.0) && found[0].end <= s(2.0) + ENV_FRAME);
        assert!(found[0].len() >= s(1.0) - 2 * ENV_FRAME, "{found:?}");
    }

    #[test]
    fn loudness_finds_the_floor_after_silence_and_with_slow_swings() {
        // A second of digital silence (a capture starting), then a fan
        // whose level swings slowly by about 2.5 dB either way, and from 8 s
        // speech over it, 1.5 s phrases with half a second between: the fan
        // alone isn't speech.
        let fan = noise(20.0, 13, 0.002);
        let track = |pausing: bool| -> Vec<f32> {
            (0..s(20.0))
                .map(|i| {
                    let t = i as f32 / RATE as f32;
                    let talking = t >= 8.0 && (!pausing || (t - 8.0) % 2.0 < 1.5);
                    let voice = if talking {
                        (i as f32 * 0.07).sin() * 0.014
                    } else {
                        0.0
                    };
                    if i < s(1.0) {
                        0.0
                    } else {
                        fan[i] * (1.0 + 0.25 * (t * 0.5).sin()) + voice
                    }
                })
                .collect()
        };
        let found = loud_stretches(&track(true));
        assert_eq!(found.len(), 6, "{found:?}");
        assert!(found[0].start.abs_diff(s(8.0)) <= ENV_FRAME, "{found:?}");
        // Speech that never pauses to let the fan be heard: nothing tells
        // the fan before it from someone quiet, so it is kept, as VAD off
        // keeps what it can't rule out.
        let found = loud_stretches(&track(false));
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].start.abs_diff(s(1.0)) <= ENV_FRAME, "{found:?}");
    }

    #[test]
    fn loudness_keeps_a_quiet_steady_sound_before_a_loud_one() {
        // No noise: silence, a quiet, steady sound (a held vowel, a hum),
        // then the same 20 dB louder to the end. Nothing shows the quiet one
        // is a floor (it isn't in the loud one's pauses, nor after it), so
        // it is kept.
        let track: Vec<f32> = (0..s(10.0))
            .map(|i| {
                let t = i as f32 / RATE as f32;
                let level = match t {
                    t if t < 2.0 => 0.0,
                    t if t < 6.0 => 0.002,
                    _ => 0.02,
                };
                let wobble = 1.0 + 0.2 * (t * std::f32::consts::TAU * 4.0).sin();
                (t * std::f32::consts::TAU * 150.0).sin()
                    * level
                    * std::f32::consts::SQRT_2
                    * wobble
            })
            .collect();
        let found = loud_stretches(&track);
        assert!(
            found
                .iter()
                .any(|r| r.start <= s(2.0) + ENV_FRAME && r.end >= s(6.0)),
            "{found:?}"
        );
    }

    #[test]
    fn loudness_keeps_quiet_speech_beside_loud_speech() {
        // No noise: someone quiet (about 0.002 RMS), then someone loud
        // (about 0.012). Speech is never steady, so the quiet one isn't
        // taken for a noise floor.
        let quiet = louder(&bursts(2.0, 3), 0.015);
        let loud = louder(&bursts(2.0, 5), 0.085);
        let track: Vec<f32> = quiet.iter().chain(&loud).copied().collect();
        let found = loud_stretches(&track);
        let covered = |within: Range<usize>| -> usize {
            found
                .iter()
                .map(|r| {
                    r.end
                        .min(within.end)
                        .saturating_sub(r.start.max(within.start))
                })
                .sum()
        };
        assert!(covered(span(0.0, 2.0)) > s(1.5), "{found:?}");
        assert!(covered(span(2.0, 4.0)) > s(1.5), "{found:?}");
    }

    #[test]
    fn transcripts_are_labelled_per_change_of_speaker() {
        let turns = vec![
            (Source::Me, "Can you summarise the last slide?".to_string()),
            (Source::Them, "Revenue grew twelve percent".to_string()),
            (Source::Them, "in Q3.".to_string()),
            (Source::Me, String::new()),
            (Source::Me, "Great.".to_string()),
        ];
        assert_eq!(
            format_transcript(&turns, true),
            "Me: Can you summarise the last slide?\nThem: Revenue grew twelve percent in Q3.\nMe: Great."
        );
        assert_eq!(
            format_transcript(&turns, false),
            "Can you summarise the last slide? Revenue grew twelve percent in Q3. Great."
        );
        assert_eq!(format_transcript(&[], true), "");
        // Typed directly, the lines are joined (Enter would send each).
        assert_eq!(
            one_line(&format_transcript(&turns, true)),
            "Me: Can you summarise the last slide? Them: Revenue grew twelve percent in Q3. Me: Great."
        );
    }

    #[test]
    fn ranges_overlap_only_when_they_share_time() {
        assert!(overlaps(&(0..10), &(5..15)));
        assert!(!overlaps(&(0..10), &(10..20)));
    }

    /// [`echo_paths`] over all of `mic` and `system`, the speakers playing
    /// where [`cancel_echo`] finds them playing.
    fn compare(mic: &[f32], system: &[f32]) -> Vec<Compared> {
        let levels: Vec<f32> = (0..system.len().div_ceil(AEC_FRAME))
            .map(|j| rms(&aec_frame(system, j * AEC_FRAME)))
            .collect();
        let gain = reference_gain(system, &levels).unwrap_or(1.0);
        let playing: Vec<bool> = levels
            .iter()
            .map(|&level| level * gain > AEC_PLAYING_LEVEL)
            .collect();
        echo_paths(mic, system, &playing, &|| false).expect("not cancelled")
    }

    /// The best block of [`compare`].
    fn path(mic: &[f32], system: &[f32]) -> EchoPath {
        compare(mic, system)
            .into_iter()
            .map(|block| block.path)
            .max_by(|a, b| a.ratio.total_cmp(&b.ratio))
            .expect("compared")
    }

    /// `audio` `seconds` earlier: the system channel queued behind the
    /// microphone.
    fn ahead(audio: &[f32], seconds: f64) -> Vec<f32> {
        audio[s(seconds)..]
            .iter()
            .copied()
            .chain(std::iter::repeat_n(0.0, s(seconds)))
            .collect()
    }

    /// `system` as a room echoes it, at `gain`, `delay(t)` seconds late at
    /// each time `t`.
    fn moving_echo(system: &[f32], delay: impl Fn(f64) -> f64, gain: f32) -> Vec<f32> {
        (0..system.len())
            .map(|i| {
                let t = i as f64 / RATE as f64;
                let at = (t - delay(t)) * RATE as f64;
                if at < 0.0 || at as usize + 1 >= system.len() {
                    return 0.0;
                }
                let (j, f) = (at as usize, at.fract() as f32);
                (system[j] * (1.0 - f) + system[j + 1] * f) * gain
            })
            .collect()
    }

    #[test]
    fn the_echo_check_finds_a_copy_of_the_speakers_at_its_delay() {
        let system = bursts(12.0, 7);
        let voice = only(&louder(&talk(12.0, 3), 0.3), span(6.0, 9.0));
        for (label, echo, delay) in [
            ("60 ms late", echo_of(&system, 0.06, 0.3), 0.06),
            // As late, and as early, as the canceller takes one out.
            ("400 ms late", echo_of(&system, 0.4, 0.3), 0.4),
            ("145 ms early", louder(&ahead(&system, 0.145), 0.3), -0.145),
            ("46 dB down", echo_of(&system, 0.06, 0.005), 0.06),
        ] {
            let found = path(&microphone(&[&echo, &voice]), &system);
            println!("{label}: {found:?}");
            assert!(found.ratio > PATH_FOUND, "{label}: {found:?}");
            let lag = (delay * RATE as f64).round() as isize;
            assert!(found.lag.abs_diff(lag) <= 2, "{label}: {found:?}");
        }
    }

    #[test]
    fn echo_out_of_the_cancellers_reach_is_left_alone() {
        // A copy 150 ms early or 450 ms late: AEC3 took out 4 dB and under
        // 1 dB of real speech's, and would only work on the voice, so it is
        // not looked for (any echo turn is left to the text backstop).
        let system = bursts(12.0, 7);
        let voice = only(&louder(&talk(12.0, 3), 0.3), span(6.0, 9.0));
        for (label, echo) in [
            ("150 ms early", louder(&ahead(&system, 0.15), 0.3)),
            ("450 ms late", echo_of(&system, 0.45, 0.3)),
        ] {
            let mic = microphone(&[&echo, &voice]);
            let found = path(&mic, &system);
            println!("{label}: {found:?}");
            assert!(found.ratio < PATH_FOUND, "{label}: {found:?}");
            assert_no_echo(&mic, &system);
        }
    }

    #[test]
    fn the_echo_check_keeps_up_with_drift_and_realignment() {
        // Two minutes of faint echo, the speakers' clock 100 ppm off the
        // microphone's (12 ms by the end), or the recorder realigning the
        // channels every 20 s (by up to 110 ms).
        let system = bursts(120.0, 7);
        let drifting = moving_echo(&system, |t| 0.06 + t * 100e-6, 0.01);
        let delays = [0.04, 0.15, 0.09, 0.12, 0.05, 0.1];
        let realigned = moving_echo(&system, |t| delays[(t / 20.0) as usize % 6], 0.01);
        for (label, echo) in [("drifting", drifting), ("realigned", realigned)] {
            let found = path(&microphone(&[&echo]), &system);
            println!("{label}: {found:?}");
            assert!(found.ratio > PATH_FOUND, "{label}: {found:?}");
        }
        // The speakers playing for 300 ms every 15 s over three minutes,
        // realigned after each pause (9 ms later each time). Fails with
        // blocks of so many frames, which then span minutes.
        let sparse: Vec<f32> = bursts(180.0, 7)
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % s(15.0) < s(0.3) { v } else { 0.0 })
            .collect();
        let echo = moving_echo(&sparse, |t| 0.04 + 0.009 * (t / 15.0).floor(), 0.0006);
        let found = path(&microphone(&[&echo]), &sparse);
        println!("now and then: {found:?}");
        assert!(found.ratio > PATH_FOUND, "now and then: {found:?}");
    }

    #[test]
    fn the_echo_check_finds_no_copy_of_unrelated_sounds() {
        for seconds in [3.0, 12.0, 60.0] {
            for (label, mic, system) in [
                (
                    "voices",
                    voiced(seconds, 11, 120.0),
                    voiced(seconds, 23, 125.0),
                ),
                (
                    "voices apart",
                    voiced(seconds, 5, 210.0),
                    voiced(seconds, 23, 125.0),
                ),
                ("talk", talk(seconds, 3), bursts(seconds, 7)),
                ("noise", noise(seconds, 5, 0.1), noise(seconds, 9, 0.1)),
            ] {
                let found = path(&microphone(&[&mic]), &system);
                println!("{seconds} s of {label}: {found:?}");
                assert!(
                    found.ratio < PATH_FOUND,
                    "{seconds} s of {label}: {found:?}"
                );
            }
        }
        // Takes shorter than a frame; under 250 ms, none is compared.
        let (mic, system) = (microphone(&[&talk(1.0, 3)]), bursts(1.0, 7));
        for seconds in [0.25, 0.4, 0.6, 0.8] {
            let found = path(&mic[..s(seconds)], &system[..s(seconds)]);
            println!("{seconds} s: {found:?}");
            assert!(found.ratio < PATH_FOUND, "{seconds} s: {found:?}");
        }
        assert!(compare(&mic[..s(0.24)], &system[..s(0.24)]).is_empty());
    }

    #[test]
    fn a_voice_on_headphones_is_not_taken_for_the_speakers() {
        // Voices on both sides: AEC3's filter converges on them by chance,
        // the user loud or quiet, but the microphone holds no copy of the
        // speakers, so it is left alone.
        let system = voiced(12.0, 23, 125.0);
        let near = voiced(12.0, 11, 120.0);
        let higher = voiced(12.0, 5, 210.0);
        for (user, gain) in [
            (&near, 0.3),
            (&near, 0.01),
            (&higher, 0.05),
            (&higher, 0.003),
        ] {
            assert_no_echo(&microphone(&[&louder(user, gain)]), &system);
        }
        // On speakers their echo goes, and the user's voice stays.
        let voice = only(&louder(&near, 0.3), span(6.0, 12.0));
        let mic = microphone(&[&echo_of(&system, 0.06, 0.3), &voice]);
        let cleaned = cancelled(&mic, &system);
        let removed = drops(&mic, &cleaned, 0.0, 6.0, 1.0);
        let lost = level_db(&voice, span(6.0, 12.0)) - level_db(&cleaned, span(6.0, 12.0));
        println!("voiced echo down {removed:.1?}, voice down {lost:.1}");
        assert!(removed.iter().all(|&r| r > 15.0), "{removed:?}");
        assert!(lost < 6.0, "voice down {lost:.1}");
    }

    #[test]
    fn echo_the_canceller_never_learns_is_left_alone() {
        // Echo over 20 dB under a voice talking all through, or in a take of
        // half a second: the copy is there, but AEC3's filter never
        // converges on it, and run anyway it took such a voice down by up to
        // 16 dB a second while barely touching the echo. (Any echo turn is
        // left to the text backstop.)
        let system = bursts(8.0, 7);
        let mic = microphone(&[&echo_of(&system, 0.06, 0.1), &voiced(8.0, 11, 120.0)]);
        let short = microphone(&[&echo_of(&system, 0.06, 0.3)[..s(0.5)]]);
        for (label, mic) in [("under a voice", &mic[..]), ("half a second", &short)] {
            let system = &system[..mic.len()];
            let found = path(mic, system);
            assert!(found.ratio > PATH_FOUND, "{label}: {found:?}");
            assert_no_echo(mic, system);
        }
    }
}
