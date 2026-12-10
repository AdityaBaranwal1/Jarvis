//! Jarvis: a Mixed recording transcribed per source.
//!
//! The recorder delivers the microphone and the system audio as two
//! sample-aligned 16 kHz channels. Each is cut into speech segments with
//! Silero (`get_speech_timestamps`, keeping short replies), or by loudness
//! with VAD off, and the stretches of microphone speech that are only the
//! speakers' echo are dropped ([`local_speech`]). What is left becomes
//! turns: one source's speech, until the other source talks in a pause or it
//! pauses for longer than [`MAX_GAP`]. Each turn is transcribed on its
//! own, so two people talking at once both come through, and the texts are
//! put back in time order: one line per change of speaker, labelled
//! "Me:"/"Them:" unless the labels are switched off.
//!
//! Design after anarlog's two-channel transcripts (MIT): one channel per
//! party, VAD per channel, merged by start time, with bleed suppression.

use std::ops::Range;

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

/// Envelope resolution for echo detection: 20 ms.
const ENV_FRAME: usize = RATE / 50;
/// How far the microphone's copy of the speakers may trail the system
/// channel (output and input latency), or lead it (the system channel is
/// queued behind the microphone by up to the recorder's lag limit).
const ECHO_MAX_TRAIL: usize = 300 * RATE / 1000 / ENV_FRAME;
const ECHO_MAX_LEAD: usize = 200 * RATE / 1000 / ENV_FRAME;
/// Below this envelope correlation with the speakers, microphone speech is
/// kept whole: there is no echo worth taking out.
const ECHO_MIN_CORRELATION: f32 = 0.5;
/// Speaker frames at least this share of the loudest one's power set the
/// echo's gain.
const LOUD_SHARE: f32 = 0.25;
/// The percentile of microphone-to-speakers power ratios taken as the
/// echo's gain: low, so frames with the user talking don't inflate it.
const GAIN_PERCENTILE: f32 = 0.25;
/// A microphone frame is the user's own when it is this much louder (in
/// power, 3 dB) than the echo predicted for it.
const ECHO_MARGIN: f32 = 2.0;
/// Per-frame power decay of the echo's reference, for the room's
/// reverberation: 3 dB per 20 ms, about a 400 ms reverb.
const TAIL_DECAY: f32 = 0.5;
/// Frames under the segment's speech level by this (power, 20 dB) are not
/// speech.
const LEVEL_FLOOR: f32 = 0.01;
/// The user's own frames closer than this stay one stretch (200 ms); shorter
/// stretches than [`LOCAL_MIN_FRAMES`] (100 ms) are blips.
const LOCAL_GAP_FRAMES: usize = 10;
const LOCAL_MIN_FRAMES: usize = 5;
/// The text backstop drops a microphone turn only when its words repeat the
/// speakers' in order (nearly all of them, and a few at least) and it
/// sounds like them at least this much.
const ECHO_TEXT_SHARE: f32 = 0.85;
const ECHO_TEXT_MIN_WORDS: usize = 4;
const ECHO_TEXT_CORRELATION: f32 = 0.5;
/// Loudness-based speech: frames this far above the channel's noise floor
/// (RMS, about 10 dB) and above -70 dBFS, bridged over 300 ms pauses.
const LOUD_ABOVE_NOISE: f32 = 3.16;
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

/// The parts of microphone speech `segment` that are the user's own, not
/// just the speakers heard through the microphone.
///
/// When the segment's loudness envelope doesn't follow the system channel's
/// (at any small offset), all of it is kept. When it does, the echo's level
/// is estimated from the frames that are mostly echo (a low percentile of
/// the microphone-to-speakers power ratio), and a frame is kept when the
/// microphone is clearly louder than that echo would be: someone talking
/// over the speakers, or in their pauses. So a short interjection inside
/// continuous echo survives, and nothing is dropped merely for sounding
/// like the speakers overall.
pub fn local_speech(mic: &[f32], system: &[f32], segment: &Range<usize>) -> Vec<Range<usize>> {
    let whole = || vec![segment.clone()];
    let Some(echo) = align_echo(mic, system, segment) else {
        return whole();
    };
    if echo.correlation < ECHO_MIN_CORRELATION {
        return whole();
    }
    let mic_power = power(mic, segment.start, segment.end);
    let frames = mic_power.len();
    // The speakers' power where the microphone would hear it, held up by a
    // decaying peak so the room's reverberation counts as echo too.
    let mut held = 0.0f32;
    let reference: Vec<f32> = echo
        .system_power
        .iter()
        .map(|&p| {
            held = p.max(held * TAIL_DECAY);
            held
        })
        .collect();
    let reference = &reference[echo.at..echo.at + frames];

    // The echo's gain: microphone over speakers power where the speakers are
    // loud, taken low so that frames with the user talking don't inflate it.
    let loudest = reference.iter().copied().fold(0.0f32, f32::max);
    let mut ratios: Vec<f32> = mic_power
        .iter()
        .zip(reference)
        .filter(|(_, &r)| r > 0.0 && r >= loudest * LOUD_SHARE)
        .map(|(&m, &r)| m / r)
        .collect();
    if ratios.is_empty() {
        return whole();
    }
    ratios.sort_by(f32::total_cmp);
    let gain = ratios[(ratios.len() as f32 * GAIN_PERCENTILE) as usize];

    // Frames quieter than the segment's speech by far are not speech at all.
    let mut levels = mic_power.clone();
    levels.sort_by(f32::total_cmp);
    let floor = levels[levels.len() * 9 / 10] * LEVEL_FLOOR;
    let own: Vec<bool> = mic_power
        .iter()
        .zip(reference)
        .map(|(&m, &r)| m > floor && m > ECHO_MARGIN * gain * r)
        .collect();

    // Runs of the user's own frames, bridged over short dips and without
    // blips, back in samples.
    let mut runs: Vec<Range<usize>> = Vec::new();
    for (i, _) in own.iter().enumerate().filter(|(_, &own)| own) {
        match runs.last_mut() {
            Some(run) if i <= run.end + LOCAL_GAP_FRAMES => run.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs.into_iter()
        .filter(|run| run.len() >= LOCAL_MIN_FRAMES)
        .map(|run| {
            let start = segment.start + run.start * ENV_FRAME;
            // The last frame takes the segment's leftover samples.
            let end = if run.end == frames {
                segment.end
            } else {
                segment.start + run.end * ENV_FRAME
            };
            start..end
        })
        .collect()
}

/// How closely microphone speech in `range` follows the speakers (envelope
/// correlation at the best small offset; 0 when it can't be measured).
pub fn echo_correlation(mic: &[f32], system: &[f32], range: &Range<usize>) -> f32 {
    align_echo(mic, system, range).map_or(0.0, |echo| echo.correlation)
}

/// The system channel lined up with a stretch of microphone audio.
struct EchoAlignment {
    /// Envelope correlation at the best offset.
    correlation: f32,
    /// The system channel's power per frame, widened by the offsets tried.
    system_power: Vec<f32>,
    /// The frame of `system_power` that lines up with the stretch's first.
    at: usize,
}

fn align_echo(mic: &[f32], system: &[f32], segment: &Range<usize>) -> Option<EchoAlignment> {
    let mic_env = envelope(mic, segment.start, segment.end);
    if mic_env.len() < 5 {
        return None;
    }
    // The system channel over the segment, widened by the offsets tried.
    let lead = ECHO_MAX_LEAD * ENV_FRAME;
    let from = segment.start.saturating_sub(ECHO_MAX_TRAIL * ENV_FRAME);
    let system_power = power(system, from, segment.end + lead);
    let sys_env: Vec<f32> = system_power.iter().map(|p| p.sqrt()).collect();
    // System frame index aligned with mic frame 0 at offset zero.
    let origin = (segment.start - from) / ENV_FRAME;
    let mut best: Option<(f32, usize)> = None;
    for trail in -(ECHO_MAX_LEAD as isize)..=(ECHO_MAX_TRAIL as isize) {
        // The microphone trails the system channel by `trail` frames.
        let at = origin as isize - trail;
        if at < 0 || at as usize + mic_env.len() > sys_env.len() {
            continue;
        }
        let at = at as usize;
        if let Some(r) = correlation(&mic_env, &sys_env[at..at + mic_env.len()]) {
            if best.is_none_or(|(b, _)| r > b) {
                best = Some((r, at));
            }
        }
    }
    best.map(|(correlation, at)| EchoAlignment {
        correlation,
        system_power,
        at,
    })
}

/// Mean square per [`ENV_FRAME`] of `audio[from..to]` (clamped to the
/// audio; a partial last frame is left out).
fn power(audio: &[f32], from: usize, to: usize) -> Vec<f32> {
    let to = to.min(audio.len());
    if from >= to {
        return Vec::new();
    }
    audio[from..to]
        .chunks_exact(ENV_FRAME)
        .map(|frame| frame.iter().map(|s| s * s).sum::<f32>() / ENV_FRAME as f32)
        .collect()
}

/// RMS per [`ENV_FRAME`] of `audio[from..to]`.
fn envelope(audio: &[f32], from: usize, to: usize) -> Vec<f32> {
    power(audio, from, to).into_iter().map(f32::sqrt).collect()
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
/// switched off, or failed): every stretch clearly above the channel's noise
/// floor, so quiet speech a detector might miss still reaches the model.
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
    let noise = sorted[sorted.len() / 10];
    let threshold = (noise * LOUD_ABOVE_NOISE).max(LOUD_MIN_LEVEL);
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

/// Whether microphone turn `range`, transcribed as `me`, is the speakers'
/// echo after all: it sounds like them (envelope correlation) and its words
/// repeat what they said meanwhile (`them`) in the same order. Both are
/// required, so a reply that merely shares words ("I do not agree" over
/// "I do agree"), or words repeated on headphones, is kept.
pub fn repeats_the_speakers(
    mic: &[f32],
    system: &[f32],
    range: &Range<usize>,
    me: &str,
    them: &str,
) -> bool {
    echoes_text(me, them) && echo_correlation(mic, system, range) >= ECHO_TEXT_CORRELATION
}

/// Whether nearly all of `me`'s words, and at least a few, appear in `them`
/// in the same order.
fn echoes_text(me: &str, them: &str) -> bool {
    let me = words(me);
    if me.len() < ECHO_TEXT_MIN_WORDS {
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

    /// What the microphone hears: `system` 60 ms later at `gain`, the user's
    /// `voice` (as long as it lasts), and a little hiss.
    fn microphone(system: &[f32], gain: f32, voice: &[f32]) -> Vec<f32> {
        let delay = s(0.06);
        let hiss = bursts(system.len() as f64 / RATE as f64, 99);
        (0..system.len())
            .map(|i| {
                let echo = if i >= delay {
                    system[i - delay] * gain
                } else {
                    0.0
                };
                echo + voice.get(i).copied().unwrap_or(0.0) + hiss[i] * 0.002
            })
            .collect()
    }

    /// Samples of `ranges` inside `within`.
    fn covered(ranges: &[Range<usize>], within: &Range<usize>) -> usize {
        ranges
            .iter()
            .map(|r| {
                r.end
                    .min(within.end)
                    .saturating_sub(r.start.max(within.start))
            })
            .sum()
    }

    #[test]
    fn the_speakers_heard_by_the_microphone_are_echo() {
        let system = bursts(4.0, 7);
        let mic = microphone(&system, 0.2, &[]);
        let segment = span(0.5, 3.5);
        let r = echo_correlation(&mic, &system, &segment);
        assert!(r > 0.9, "correlation {r}");
        let kept = local_speech(&mic, &system, &segment);
        assert!(covered(&kept, &segment) < s(0.15), "kept {kept:?}");
    }

    #[test]
    fn talking_over_the_speakers_keeps_the_voice() {
        let system = bursts(4.0, 7);
        let voice: Vec<f32> = bursts(4.0, 3).iter().map(|v| v * 0.5).collect();
        let mic = microphone(&system, 0.1, &voice);
        let segment = span(0.5, 3.5);
        let kept = local_speech(&mic, &system, &segment);
        assert!(covered(&kept, &segment) > s(2.7), "kept {kept:?}");
        // Speech while the speakers are silent is never touched.
        let silent = vec![0.0; system.len()];
        assert_eq!(local_speech(&voice, &silent, &segment), vec![segment]);
    }

    #[test]
    fn an_interjection_inside_continuous_echo_is_kept() {
        // Echo throughout, and the user says something for one second
        // without a pause either side, about as loud as the echo's peaks:
        // the segment as a whole still follows the speakers (the old filter
        // dropped all of it), but the interjection is the user's.
        let system = bursts(4.0, 7);
        let steady = bursts(4.0, 11);
        let voice: Vec<f32> = (0..system.len())
            .map(|i| {
                if (s(1.0)..s(2.0)).contains(&i) {
                    // Noise at a steady level, like a sustained voice.
                    steady[i].signum() * 0.06
                } else {
                    0.0
                }
            })
            .collect();
        let mic = microphone(&system, 0.2, &voice);
        let segment = span(0.5, 3.5);
        let r = echo_correlation(&mic, &system, &segment);
        assert!(
            r >= ECHO_MIN_CORRELATION,
            "correlation {r}: not echo-dominated"
        );
        let kept = local_speech(&mic, &system, &segment);
        let inside = covered(&kept, &span(1.0, 2.0));
        let outside = covered(&kept, &segment) - covered(&kept, &span(0.9, 2.1));
        // Most of it: the rest is where the echo peaks are as loud as the
        // voice, and the clip a model hears is padded by [`PAD`] anyway.
        assert!(inside > s(0.75), "kept {kept:?}");
        assert!(outside < s(0.2), "kept {kept:?}");
    }

    #[test]
    fn speech_either_side_of_removed_echo_stays_apart() {
        // The user's two stretches around echo that was taken out, while the
        // speakers kept talking: joined, the echo would be transcribed too.
        let me = [span(1.0, 1.5), span(2.0, 2.5)];
        let them = [span(0.5, 3.0)];
        let turns = plan_turns(&me, &them);
        assert_eq!(turns.len(), 3, "{turns:?}");
        assert_eq!(turns[2].range, span(2.0, 2.5));
    }

    #[test]
    fn only_speech_that_sounds_and_reads_like_the_speakers_is_their_echo() {
        let system = bursts(4.0, 7);
        let echo = microphone(&system, 0.2, &[]);
        let range = span(0.5, 3.5);
        let them = "The speakers say orange grape.";
        assert!(repeats_the_speakers(
            &echo,
            &system,
            &range,
            "the speakers say orange",
            them
        ));
        // Other words, or the same words in another order, are a reply.
        for reply in ["I think we should ship it", "orange say the speakers"] {
            assert!(!repeats_the_speakers(&echo, &system, &range, reply, them));
        }
        // Sharing most words isn't enough: a contradiction is kept.
        assert!(!repeats_the_speakers(
            &echo,
            &system,
            &range,
            "I do not agree",
            "I do agree"
        ));
        // A short reply can share a word or two by chance.
        assert!(!repeats_the_speakers(
            &echo,
            &system,
            &range,
            "yes grape",
            "orange grape yes"
        ));
        // On headphones the microphone hears no speakers: someone repeating
        // what was said is kept.
        let voice = microphone(&vec![0.0; system.len()], 0.0, &bursts(4.0, 3));
        assert!(!repeats_the_speakers(
            &voice,
            &system,
            &range,
            "the speakers say orange",
            them
        ));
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
