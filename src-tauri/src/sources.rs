//! Jarvis: a Mixed recording transcribed per source.
//!
//! The recorder delivers the microphone and the system audio as two
//! sample-aligned 16 kHz channels. The speakers' echo is cancelled out of
//! the microphone channel first ([`cancel_echo`], WebRTC's AEC3), then each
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

use log::warn;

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
/// How long the canceller adapts before the recording is run through it, in
/// frames (20 s), and the silence after that (500 ms).
const AEC_WARM_UP: isize = 2000;
const AEC_PAUSE: usize = 50;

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
/// Loudness-based speech: frames this far above the channel's noise floor
/// (RMS, about 10 dB) and above -70 dBFS, bridged over 300 ms pauses. The
/// floor counts only when the loud frames are this far above the quiet
/// ones (RMS, 20 dB).
const LOUD_ABOVE_NOISE: f32 = 3.16;
const LOUD_RANGE: f32 = 10.0;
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

/// The microphone channel with the speakers' echo cancelled: WebRTC's echo
/// canceller (AEC3, the one calls use, via `sonora`) with the system channel
/// as its reference. What is left is the user's own voice, also while both
/// talk at once; with headphones (no echo) it passes through. `None` if
/// `is_cancelled` turned true meanwhile (checked every second of audio).
///
/// The whole recording is at hand, so the canceller first adapts where the
/// speakers start playing ([`AEC_WARM_UP`]): started cold it takes every
/// sound for echo for a few seconds, the user's first words with it, even
/// on headphones.
pub fn cancel_echo(
    mic: &[f32],
    system: &[f32],
    is_cancelled: &dyn Fn() -> bool,
) -> Option<Vec<f32>> {
    let Some(first_sound) = system
        .chunks(ENV_FRAME)
        .position(|frame| rms(frame) > LOUD_MIN_LEVEL)
    else {
        // Nothing (audible) was played: nothing to cancel.
        return Some(mic.to_vec());
    };
    let stream = sonora::StreamConfig::new(RATE as u32, 1);
    let mut canceller = sonora::AudioProcessing::builder()
        .config(sonora::Config {
            echo_canceller: Some(sonora::config::EchoCanceller::default()),
            ..Default::default()
        })
        .capture_config(stream)
        .render_config(stream)
        .build();
    let lead = (AEC_RENDER_LEAD / AEC_FRAME) as isize;
    let frames = mic.len().div_ceil(AEC_FRAME) as isize;
    let first = (first_sound * ENV_FRAME / AEC_FRAME) as isize;
    let mut out = [0.0f32; AEC_FRAME];
    let mut cleaned = vec![0.0f32; mic.len()];
    let mut run = || -> Result<Option<()>, sonora::Error> {
        // Adapt: to the room's echo, or to there being none.
        for (n, k) in (first - lead..(first + AEC_WARM_UP).min(frames)).enumerate() {
            if n % 100 == 0 && is_cancelled() {
                return Ok(None);
            }
            aec_step(&mut canceller, mic, system, k, &mut out)?;
        }
        // A pause, so what played then isn't taken for what plays next.
        for _ in 0..AEC_PAUSE {
            aec_step(&mut canceller, &[], &[], 0, &mut out)?;
        }
        // The recording, from the system channel's start: the microphone
        // frames before the first are silence.
        for k in -lead..frames {
            if k % 100 == 0 && is_cancelled() {
                return Ok(None);
            }
            aec_step(&mut canceller, mic, system, k, &mut out)?;
            if k >= 0 {
                let start = k as usize * AEC_FRAME;
                let end = (start + AEC_FRAME).min(mic.len());
                cleaned[start..end].copy_from_slice(&out[..end - start]);
            }
        }
        Ok(Some(()))
    };
    match run() {
        Ok(done) => done.map(|()| cleaned),
        Err(e) => {
            // Keep the user's speech over removing the speakers'.
            warn!("Mixed capture: echo cancellation failed ({e}); using the microphone as is");
            Some(mic.to_vec())
        }
    }
}

/// One frame through the canceller: microphone frame `k` (silence outside
/// the recording) as the capture, with the system channel
/// [`AEC_RENDER_LEAD`] ahead of it as the reference. The canceller must hear
/// the speakers before the microphone does, and the system channel can
/// trail the microphone by up to the recorder's lag. The cleaned frame goes
/// to `out`.
fn aec_step(
    canceller: &mut sonora::AudioProcessing,
    mic: &[f32],
    system: &[f32],
    k: isize,
    out: &mut [f32; AEC_FRAME],
) -> Result<(), sonora::Error> {
    let start = k * AEC_FRAME as isize;
    let far = aec_frame(system, start + AEC_RENDER_LEAD as isize);
    let near = aec_frame(mic, start);
    let mut far_out = [0.0f32; AEC_FRAME];
    canceller.process_render_f32(&[&far], &mut [&mut far_out])?;
    canceller.process_capture_f32(&[&near], &mut [out])
}

/// `track[start..]`'s first frame, silence where it lies outside the track.
fn aec_frame(track: &[f32], start: isize) -> [f32; AEC_FRAME] {
    let mut frame = [0.0f32; AEC_FRAME];
    for (i, sample) in frame.iter_mut().enumerate() {
        let at = start + i as isize;
        if at >= 0 {
            if let Some(&s) = track.get(at as usize) {
                *sample = s;
            }
        }
    }
    frame
}

fn rms(audio: &[f32]) -> f32 {
    (audio.iter().map(|s| s * s).sum::<f32>() / audio.len().max(1) as f32).sqrt()
}

/// How much louder (+) or quieter (-) `after` is than `before` overall, in
/// dB (0 when either is silent): for the log, what the canceller took out.
pub fn level_change_db(before: &[f32], after: &[f32]) -> f32 {
    let energy = |audio: &[f32]| audio.iter().map(|&s| f64::from(s * s)).sum::<f64>();
    let (before, after) = (energy(before), energy(after));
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
    let sys_env = envelope(system, from, range.end + lead);
    // System frame index aligned with mic frame 0 at offset zero.
    let origin = (range.start - from) / ENV_FRAME;
    let mut best = 0.0f32;
    for trail in -(ECHO_MAX_LEAD as isize)..=(ECHO_MAX_TRAIL as isize) {
        // The microphone trails the system channel by `trail` frames.
        let at = origin as isize - trail;
        if at < 0 || at as usize + mic_env.len() > sys_env.len() {
            continue;
        }
        let at = at as usize;
        if let Some(r) = correlation(&mic_env, &sys_env[at..at + mic_env.len()]) {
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
/// switched off, or failed). Only a clear noise floor is left out: when the
/// channel's quietest frames aren't far below its loud ones (continuous
/// speech, steady noise), everything that isn't near-silence is kept.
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
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let quiet = sorted[sorted.len() / 10];
    let loud = sorted[sorted.len() * 9 / 10];
    let threshold = if loud > quiet * LOUD_RANGE {
        (quiet * LOUD_ABOVE_NOISE).max(LOUD_MIN_LEVEL)
    } else {
        LOUD_MIN_LEVEL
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
/// shares words ("I do not agree" over "I do agree"), or words repeated on
/// headphones, is kept.
pub fn repeats_the_speakers(echo_likeness: f32, me: &str, them: &str) -> bool {
    if echo_likeness < ECHO_TEXT_CORRELATION {
        return false;
    }
    let me = words(me);
    if !(ECHO_TEXT_MIN_WORDS..=ECHO_TEXT_MAX_WORDS).contains(&me.len()) {
        return false;
    }
    let them = words(them);
    common_subsequence(&me, &them) as f32 >= ECHO_TEXT_SHARE * me.len() as f32
}

/// The length of the longest common subsequence of `a` and `b`.
fn common_subsequence(a: &[String], b: &[String]) -> usize {
    let mut row = vec![0usize; b.len() + 1];
    for x in a {
        let mut diagonal = 0;
        for (j, y) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = if x == y {
                diagonal + 1
            } else {
                above.max(row[j])
            };
            diagonal = above;
        }
    }
    row[b.len()]
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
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
        let part = &audio[range];
        let power = part.iter().map(|&x| f64::from(x * x)).sum::<f64>() / part.len() as f64;
        (10.0 * power.max(1e-20).log10()) as f32
    }

    fn louder(audio: &[f32], gain: f32) -> Vec<f32> {
        audio.iter().map(|x| x * gain).collect()
    }

    #[test]
    fn the_speakers_echo_is_cancelled() {
        let system = bursts(8.0, 7);
        let mic = microphone(&[&echo_of(&system, 0.06, 0.3)]);
        let cleaned = cancel_echo(&mic, &system, &|| false).unwrap();
        assert_eq!(cleaned.len(), mic.len());
        // From the start: the canceller adapted first.
        let removed = level_db(&mic, span(0.0, 8.0)) - level_db(&cleaned, span(0.0, 8.0));
        println!("echo down {removed:.1} dB");
        assert!(removed > 15.0, "echo down {removed:.1} dB");
        assert!(level_change_db(&mic, &cleaned) < -10.0);
    }

    #[test]
    fn talking_over_the_speakers_keeps_the_voice() {
        let system = bursts(8.0, 7);
        let voice: Vec<f32> = bursts(8.0, 3)
            .iter()
            .enumerate()
            .map(|(i, v)| if i >= s(4.0) { v * 0.5 } else { 0.0 })
            .collect();
        let mic = microphone(&[&echo_of(&system, 0.06, 0.3), &voice]);
        let cleaned = cancel_echo(&mic, &system, &|| false).unwrap();
        // Both talking: the voice is still there, at about its level, and
        // the cleaned microphone follows it rather than the speakers.
        let window = span(4.5, 7.5);
        let lost = level_db(&voice, window.clone()) - level_db(&cleaned, window.clone());
        let follows = echo_correlation(&cleaned, &voice, &window);
        println!("voice down {lost:.1} dB, follows it at {follows:.2}");
        assert!(lost < 6.0, "voice down {lost:.1} dB");
        assert!(follows > 0.8, "follows the voice at {follows:.2}");
    }

    #[test]
    fn without_echo_the_microphone_passes_through() {
        let voice = louder(&bursts(8.0, 3), 0.5);
        // Nothing played: untouched.
        let silent = vec![0.0; voice.len()];
        assert_eq!(cancel_echo(&voice, &silent, &|| false), Some(voice.clone()));
        // Headphones: the speakers play but the microphone hears only the
        // user, who is kept at their level, first words included.
        let system = bursts(8.0, 7);
        let mic = microphone(&[&voice]);
        let cleaned = cancel_echo(&mic, &system, &|| false).unwrap();
        for second in 0..8 {
            let range = span(second as f64, second as f64 + 1.0);
            let lost = level_db(&mic, range.clone()) - level_db(&cleaned, range);
            assert!(lost < 3.0, "voice down {lost:.1} dB in second {second}");
        }
        // Only a faint hiss played: nothing to cancel either.
        let hiss: Vec<f32> = louder(&system, 1e-4);
        assert_eq!(cancel_echo(&voice, &hiss, &|| false), Some(voice.clone()));
    }

    #[test]
    fn cancelling_echo_stops_on_a_cancel() {
        let system = bursts(2.0, 7);
        let mic = microphone(&[&echo_of(&system, 0.06, 0.3)]);
        assert_eq!(cancel_echo(&mic, &system, &|| true), None);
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
        // Sharing most words isn't enough: a contradiction is kept.
        assert!(!repeats_the_speakers(
            0.9,
            "I do not agree with the proposed plan",
            "I do agree with the proposed plan"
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
}
