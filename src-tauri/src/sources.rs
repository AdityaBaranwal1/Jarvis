//! Jarvis: a Mixed recording transcribed per source.
//!
//! The recorder delivers the microphone and the system audio as two
//! sample-aligned 16 kHz channels. Each is cut into speech segments with the
//! rule long-form chunking cuts at (Silero's `get_speech_timestamps`), and
//! microphone speech that only echoes the speakers is dropped. What is left
//! becomes turns: one source's speech, until the other source starts talking
//! or it pauses for longer than [`MAX_GAP`]. Each turn is transcribed on its
//! own, so two people talking at once both come through, and the texts are
//! put back in time order: one line per change of speaker, labelled
//! "Me:"/"Them:" unless the labels are switched off.
//!
//! Design after anarlog's two-channel transcripts (MIT): one channel per
//! party, VAD per channel, merged by start time, with bleed suppression.

use std::collections::HashSet;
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
/// Envelope correlation above which microphone speech is the speakers'
/// echo. Someone talking over the speakers adds an envelope of their own,
/// which pulls it well below this.
const ECHO_CORRELATION: f32 = 0.75;
/// Microphone text whose words mostly repeat what the speakers said at the
/// same time is echo too (the backstop for what the envelopes missed).
const ECHO_TEXT_SHARE: f32 = 0.7;
const ECHO_TEXT_MIN_WORDS: usize = 3;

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
/// joins the turn before it if that turn is the same source's and the gap
/// is at most [`MAX_GAP`]; any segment of the other source in between
/// starts a new turn.
pub fn plan_turns(me: &[Range<usize>], them: &[Range<usize>]) -> Vec<Turn> {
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
                    && segment.range.start <= last.range.end + MAX_GAP =>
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
    let start = range.start.saturating_sub(PAD).min(track.len());
    let end = (range.end + PAD).min(track.len()).max(start);
    let mut clip = track[start..end].to_vec();
    if clip.len() < MIN_CLIP {
        clip.resize(MIN_CLIP, 0.0);
    }
    clip
}

/// Whether the microphone's speech in `segment` is just the speakers heard
/// through the microphone: its loudness envelope follows the system
/// channel's closely at some small offset.
pub fn is_echo(mic: &[f32], system: &[f32], segment: &Range<usize>) -> bool {
    let mic_env = envelope(mic, segment.start, segment.end);
    if mic_env.len() < 5 {
        return false;
    }
    // The system channel over the segment, widened by the offsets tried.
    let lead = ECHO_MAX_LEAD * ENV_FRAME;
    let from = segment.start.saturating_sub(ECHO_MAX_TRAIL * ENV_FRAME);
    let sys_env = envelope(system, from, segment.end + lead);
    // System frame index aligned with mic frame 0 at offset zero.
    let origin = (segment.start - from) / ENV_FRAME;
    let mut best = f32::MIN;
    for trail in -(ECHO_MAX_LEAD as isize)..=(ECHO_MAX_TRAIL as isize) {
        // The microphone trails the system channel by `trail` frames.
        let Some(at) = (origin as isize).checked_sub(trail) else {
            continue;
        };
        if at < 0 {
            continue;
        }
        let at = at as usize;
        if at + mic_env.len() > sys_env.len() {
            continue;
        }
        if let Some(r) = correlation(&mic_env, &sys_env[at..at + mic_env.len()]) {
            best = best.max(r);
        }
    }
    best >= ECHO_CORRELATION
}

/// RMS per [`ENV_FRAME`] of `audio[from..to]` (clamped to the audio).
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

/// Whether a microphone turn's text mostly repeats what the speakers said
/// meanwhile (`them`): most of its words, and at least a few, appear there.
pub fn echoes_text(me: &str, them: &str) -> bool {
    let me = words(me);
    if me.len() < ECHO_TEXT_MIN_WORDS {
        return false;
    }
    let them: HashSet<String> = words(them).into_iter().collect();
    let shared = me.iter().filter(|word| them.contains(*word)).count();
    shared as f32 >= ECHO_TEXT_SHARE * me.len() as f32
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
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

    #[test]
    fn the_speakers_heard_by_the_microphone_are_echo() {
        let system = bursts(4.0, 7);
        // The microphone hears them 60 ms later, quieter, over a little hiss.
        let delay = s(0.06);
        let hiss = bursts(4.0, 99);
        let mic: Vec<f32> = (0..system.len())
            .map(|i| {
                let echo = if i >= delay {
                    system[i - delay] * 0.2
                } else {
                    0.0
                };
                echo + hiss[i] * 0.002
            })
            .collect();
        assert!(is_echo(&mic, &system, &span(0.5, 3.5)));
    }

    #[test]
    fn talking_over_the_speakers_is_not_echo() {
        let system = bursts(4.0, 7);
        let voice = bursts(4.0, 3);
        let delay = s(0.06);
        let mic: Vec<f32> = (0..system.len())
            .map(|i| {
                let echo = if i >= delay {
                    system[i - delay] * 0.1
                } else {
                    0.0
                };
                echo + voice[i] * 0.5
            })
            .collect();
        assert!(!is_echo(&mic, &system, &span(0.5, 3.5)));
        // Nor is speech while the speakers are silent.
        let silent = vec![0.0; system.len()];
        assert!(!is_echo(&voice, &silent, &span(0.5, 3.5)));
    }

    #[test]
    fn repeated_words_are_echo_text_but_short_replies_are_kept() {
        assert!(echoes_text(
            "the speakers say orange",
            "The speakers say orange grape."
        ));
        assert!(!echoes_text(
            "I think we should ship it",
            "The speakers say orange grape."
        ));
        // A short reply can share its words by chance.
        assert!(!echoes_text("yes grape", "orange grape yes"));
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
    }

    #[test]
    fn ranges_overlap_only_when_they_share_time() {
        assert!(overlaps(&(0..10), &(5..15)));
        assert!(!overlaps(&(0..10), &(10..20)));
    }
}
