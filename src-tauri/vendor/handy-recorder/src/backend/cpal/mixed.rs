//! Jarvis patch: "Mixed" capture — a microphone and an output device's
//! loopback as one two-channel stream (dictating over a call, transcribing a
//! meeting): channel 0 is the microphone, channel 1 the system audio, each
//! at unity gain and sample-aligned, so the app can transcribe each voice on
//! its own. `Channels::MixToMono` averages the two.
//!
//! The microphone is the clock. Each microphone callback emits exactly its
//! own span of audio, paired with whatever system audio arrived meanwhile, or
//! silence when none did (loopback delivers nothing while nothing plays, and
//! a device may simply call back late). Both streams are brought to the higher
//! of the two sample rates by linear interpolation, so neither is ever
//! downsampled here and nothing aliases; the engine's resampler then
//! band-limits both channels to the recording rate. A lock-free queue carries
//! the system audio between the two real-time threads; when the device clocks
//! drift apart (or the microphone starts later) it is trimmed back, so system
//! audio never trails the microphone by more than [`MAX_LAG_MS`]; after it runs
//! dry it is re-primed to [`TARGET_LAG_MS`] before it resumes, so a late device
//! doesn't chop the audio into slivers.
//!
//! If the system audio stream fails (its device is unplugged, or the output
//! goes away), or can't be opened at all, the recording continues with the
//! microphone and a silent system channel, and a warning is logged; only a
//! microphone failure ends it. From then on that stream's audio is dropped
//! even if it keeps arriving: PulseAudio moves a removed source's streams to
//! another source, often the microphone itself, which would otherwise come
//! back as a second copy of the microphone.
//!
//! Real-time rules hold on both data callbacks and both error callbacks: no
//! allocation (scratch buffers are sized up front), no locks, no logging. The
//! system stream's errors only update atomics, reported from the watchdog.
//!
//! Prior art (MIT): the same mic-as-clock + zero-fill design as Handy PR #1259
//! (which appended surplus loopback after the mic instead of holding it),
//! Meetily's ring-buffer mixer and anarlog's capture joiner.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use rtrb::{Consumer, Producer, RingBuffer};

use super::super::{
    BackendError, DataCallback, DeviceFormat, ErrorCallback, InputData, InputSample, InputStream,
    OpenDevice, SampleFormat,
};
use crate::InputDevice;

/// Frames converted to mono per step.
const CHUNK: usize = 1024;
/// System audio queued between the threads, at most.
const QUEUE_MS: usize = 2000;
/// Trim the queue once system audio trails the microphone by more than this...
const MAX_LAG_MS: usize = 150;
/// ...back down to this (also the refill level after the queue runs dry).
const TARGET_LAG_MS: usize = 40;
/// Channels a Mixed device delivers: the microphone, then the system audio.
pub(crate) const CHANNELS: u16 = 2;

/// Times a Mixed recorder lost (or never got) its system audio, process-wide.
/// The app compares it with the value at open to rebuild a degraded recorder
/// before its next recording (`crate::mixed_system_failures`).
static SYSTEM_FAILURES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn system_failures() -> u64 {
    SYSTEM_FAILURES.load(Ordering::Acquire)
}

/// Records a system audio failure (see [`SYSTEM_FAILURES`]).
pub(super) fn note_system_failure() {
    SYSTEM_FAILURES.fetch_add(1, Ordering::AcqRel);
}

/// Wraps an opened microphone and an opened loopback device (`None`: the
/// output couldn't be opened, so the system channel stays silent; the caller
/// counts that failure).
pub(super) fn open(
    id: &str,
    mic: Box<dyn OpenDevice>,
    sys: Option<Box<dyn OpenDevice>>,
) -> Box<dyn OpenDevice> {
    let mic_info = mic.info();
    let info = InputDevice {
        id: id.to_owned(),
        name: match &sys {
            Some(sys) => format!("{} + {}", mic_info.name, sys.info().name),
            None => mic_info.name.clone(),
        },
        occurrence: 0,
        backend: mic_info.backend.clone(),
        is_default: false,
        id_is_stable: mic_info.id_is_stable,
        channels: Some(CHANNELS),
        is_monitor: false,
    };
    let mic_rate = mic.format().sample_rate;
    let rate = sys
        .as_ref()
        .map_or(mic_rate, |sys| mic_rate.max(sys.format().sample_rate));
    match &sys {
        Some(sys) => log::debug!(
            "mixed capture: {:?} ({:?}) + {:?} ({:?}) at {rate} Hz",
            mic_info.name,
            mic.format(),
            sys.info().name,
            sys.format()
        ),
        None => log::debug!(
            "mixed capture: {:?} ({:?}) with a silent system channel at {rate} Hz",
            mic_info.name,
            mic.format()
        ),
    }
    Box::new(MixedOpenDevice {
        info,
        mic,
        sys,
        rate,
    })
}

struct MixedOpenDevice {
    info: InputDevice,
    mic: Box<dyn OpenDevice>,
    sys: Option<Box<dyn OpenDevice>>,
    rate: u32,
}

impl OpenDevice for MixedOpenDevice {
    fn info(&self) -> &InputDevice {
        &self.info
    }

    fn format(&self) -> DeviceFormat {
        DeviceFormat {
            sample_rate: self.rate,
            channels: CHANNELS,
            sample_format: SampleFormat::F32,
        }
    }

    fn start(
        self: Box<Self>,
        data: DataCallback,
        error: ErrorCallback,
    ) -> Result<Box<dyn InputStream>, BackendError> {
        let Self { mic, sys, rate, .. } = *self;
        let mic_format = mic.format();
        let ms = |n: usize| n * rate as usize / 1000;
        let (producer, consumer) = RingBuffer::new(ms(QUEUE_MS));

        // The microphone's errors go to the engine as they are (it alone owns
        // the engine's callback, so nothing is shared or locked). The system
        // stream only updates atomics, which `MixedStream::check_device`
        // reports from the watchdog thread: survivable errors (xruns) are
        // counted, and a fatal one marks it failed, leaving the recording on
        // the microphone.
        let sys_failed = Arc::new(AtomicBool::new(false));
        let sys_xruns = Arc::new(AtomicU64::new(0));
        let sys_error: ErrorCallback = {
            let failed = Arc::clone(&sys_failed);
            let xruns = Arc::clone(&sys_xruns);
            Box::new(move |e: BackendError| {
                if e.kind.stream_survives() {
                    xruns.fetch_add(1, Ordering::Relaxed);
                } else {
                    // A lock-free counter bump: lets the app rebuild the
                    // recorder before its next take, even while idle.
                    if !failed.swap(true, Ordering::AcqRel) {
                        note_system_failure();
                    }
                }
            })
        };

        // System audio first, so it is flowing when the microphone starts. If
        // it won't start, the system channel stays silent (the queue stays
        // empty), as when it fails later; counted so the app retries next
        // recording. Without a system device at all, the opener already
        // warned and counted it.
        let opened = sys.is_some();
        let sys_stream: Box<dyn InputStream> = match sys {
            None => {
                sys_failed.store(true, Ordering::Release);
                Box::new(NoStream)
            }
            Some(sys) => {
                let mut sys_side =
                    SysSide::new(sys.format(), rate, producer, Arc::clone(&sys_failed));
                match sys.start(
                    Box::new(move |input: InputData<'_>| sys_side.push(input)),
                    sys_error,
                ) {
                    Ok(stream) => stream,
                    Err(e) => {
                        log::warn!(
                            "mixed capture: system audio failed to start ({e}); recording the microphone only"
                        );
                        if !sys_failed.swap(true, Ordering::AcqRel) {
                            note_system_failure();
                        }
                        Box::new(NoStream)
                    }
                }
            }
        };
        let mut mic_side = MicSide::new(
            mic_format,
            rate,
            consumer,
            data,
            ms(MAX_LAG_MS),
            ms(TARGET_LAG_MS),
            Arc::clone(&sys_failed),
        );
        let mic_stream = mic.start(
            Box::new(move |input: InputData<'_>| mic_side.push(input)),
            error,
        )?;
        Ok(Box::new(MixedStream {
            mic: mic_stream,
            sys: sys_stream,
            sys_failed,
            sys_xruns,
            xruns_logged: 0,
            // Not opened: the opener already logged the microphone-only warning.
            warned: !opened,
        }))
    }
}

/// Stands in for a system audio stream that failed to start.
struct NoStream;

impl InputStream for NoStream {}

/// Dropping it stops the microphone, then the loopback.
struct MixedStream {
    mic: Box<dyn InputStream>,
    sys: Box<dyn InputStream>,
    sys_failed: Arc<AtomicBool>,
    sys_xruns: Arc<AtomicU64>,
    /// System xruns already logged.
    xruns_logged: u64,
    /// The microphone-only warning was logged.
    warned: bool,
}

impl InputStream for MixedStream {
    fn hold_headset(&mut self, hold: bool) {
        self.mic.hold_headset(hold);
    }

    /// Called on the watchdog thread (not an audio thread), so it may log.
    fn check_device(&mut self) -> Result<(), BackendError> {
        self.mic.check_device()?;
        if !self.sys_failed.load(Ordering::Acquire) {
            if let Err(e) = self.sys.check_device() {
                log::warn!("mixed capture: system audio device check failed: {e}");
                if !self.sys_failed.swap(true, Ordering::AcqRel) {
                    note_system_failure();
                }
            }
        }
        let xruns = self.sys_xruns.load(Ordering::Relaxed);
        if xruns > self.xruns_logged {
            log::debug!(
                "mixed capture: {} system audio xrun(s)",
                xruns - self.xruns_logged
            );
            self.xruns_logged = xruns;
        }
        if !self.warned && self.sys_failed.load(Ordering::Acquire) {
            // The failure was counted where it happened, so the app rebuilds
            // the recorder before its next recording.
            log::warn!("mixed capture: system audio stopped; continuing with the microphone only");
            self.warned = true;
        }
        Ok(())
    }
}

/// The loopback thread: device samples -> mono -> mixing rate -> queue.
struct SysSide {
    channels: usize,
    up: Option<Upsampler>,
    queue: Producer<f32>,
    /// The system stream failed: whatever it still delivers is dropped.
    failed: Arc<AtomicBool>,
}

impl SysSide {
    fn new(format: DeviceFormat, rate: u32, queue: Producer<f32>, failed: Arc<AtomicBool>) -> Self {
        Self {
            channels: usize::from(format.channels.max(1)),
            up: Upsampler::new(format.sample_rate, rate),
            queue,
            failed,
        }
    }

    fn push(&mut self, input: InputData<'_>) {
        if self.failed.load(Ordering::Relaxed) {
            return;
        }
        let Self {
            channels,
            up,
            queue,
            ..
        } = self;
        mono_chunks(input, *channels, |mono| {
            // A full queue (the microphone isn't consuming) drops the newest;
            // the microphone side trims to the target lag anyway.
            let mut enqueue = |s: f32| {
                let _ = queue.push(s);
            };
            match up {
                Some(up) => up.process(mono, &mut enqueue),
                None => mono.iter().copied().for_each(&mut enqueue),
            }
        });
    }
}

/// The microphone thread: device samples -> mono -> mixing rate, each paired
/// with the queued system audio as one two-channel frame, to the engine.
struct MicSide {
    channels: usize,
    up: Option<Upsampler>,
    queue: Consumer<f32>,
    data: DataCallback,
    /// One chunk at the mixing rate, interleaved microphone/system (sized for
    /// the largest upsampling ratio).
    out: Vec<f32>,
    /// Mixing-rate samples per microphone frame.
    out_per_frame: f64,
    max_lag: usize,
    target_lag: usize,
    /// The queue ran dry (or hasn't filled yet): pair silence until it holds
    /// `target_lag` again.
    priming: bool,
    /// The system stream failed: take nothing more from the queue.
    sys_failed: Arc<AtomicBool>,
}

impl MicSide {
    fn new(
        format: DeviceFormat,
        rate: u32,
        queue: Consumer<f32>,
        data: DataCallback,
        max_lag: usize,
        target_lag: usize,
        sys_failed: Arc<AtomicBool>,
    ) -> Self {
        let ratio = (rate as usize).div_ceil(format.sample_rate.max(1) as usize);
        Self {
            channels: usize::from(format.channels.max(1)),
            up: Upsampler::new(format.sample_rate, rate),
            queue,
            data,
            out: Vec::with_capacity(usize::from(CHANNELS) * (CHUNK * ratio + 2)),
            out_per_frame: f64::from(rate) / f64::from(format.sample_rate.max(1)),
            max_lag,
            target_lag,
            priming: true,
            sys_failed,
        }
    }

    fn push(&mut self, input: InputData<'_>) {
        // A failed system stream stays primed (silent) for good, so audio it
        // queued before the failure was noticed isn't delivered either.
        let sys_failed = self.sys_failed.load(Ordering::Relaxed);
        if sys_failed {
            self.priming = true;
        }
        // System audio up to this callback's own span is what it pairs with,
        // not lag: only what is queued beyond that counts against the limits
        // (a 200 ms microphone block legitimately pairs with 200 ms queued).
        let frames = input_len(input) / self.channels;
        let span = (frames as f64 * self.out_per_frame).ceil() as usize;
        trim_lag(&mut self.queue, self.max_lag + span, self.target_lag + span);
        let Self {
            channels,
            up,
            queue,
            data,
            out,
            target_lag,
            priming,
            ..
        } = self;
        mono_chunks(input, *channels, |mono| {
            // Microphone samples with a system slot after each.
            out.clear();
            let mut pair = |s: f32| {
                out.push(s);
                out.push(0.0);
            };
            match up {
                Some(up) => up.process(mono, &mut pair),
                None => mono.iter().copied().for_each(&mut pair),
            }
            if *priming && !sys_failed && queue.slots() >= *target_lag {
                *priming = false;
            }
            for system in out.iter_mut().skip(1).step_by(usize::from(CHANNELS)) {
                if !*priming {
                    match queue.pop() {
                        Ok(s) => *system = s,
                        Err(_) => *priming = true,
                    }
                }
            }
            data(InputData::F32(out.as_slice()));
        });
    }
}

/// Drops the oldest queued system audio once it trails by more than
/// `max_lag` samples, keeping the newest `target_lag`.
fn trim_lag(queue: &mut Consumer<f32>, max_lag: usize, target_lag: usize) {
    let queued = queue.slots();
    if queued > max_lag {
        if let Ok(chunk) = queue.read_chunk(queued - target_lag) {
            chunk.commit_all();
        }
    }
}

/// Samples (all channels) in one callback's block.
fn input_len(input: InputData<'_>) -> usize {
    match input {
        InputData::U8(s) => s.len(),
        InputData::I8(s) => s.len(),
        InputData::U16(s) => s.len(),
        InputData::I16(s) => s.len(),
        InputData::U24(s) => s.len(),
        InputData::I24(s) => s.len(),
        InputData::U32(s) => s.len(),
        InputData::I32(s) => s.len(),
        InputData::U64(s) => s.len(),
        InputData::I64(s) => s.len(),
        InputData::F32(s) => s.len(),
        InputData::F64(s) => s.len(),
    }
}

/// Calls `f` with the device samples averaged to mono, `CHUNK` frames at a time.
fn mono_chunks(input: InputData<'_>, channels: usize, mut f: impl FnMut(&[f32])) {
    match input {
        InputData::U8(s) => mono_chunks_of(s, channels, &mut f),
        InputData::I8(s) => mono_chunks_of(s, channels, &mut f),
        InputData::U16(s) => mono_chunks_of(s, channels, &mut f),
        InputData::I16(s) => mono_chunks_of(s, channels, &mut f),
        InputData::U24(s) => mono_chunks_of(s, channels, &mut f),
        InputData::I24(s) => mono_chunks_of(s, channels, &mut f),
        InputData::U32(s) => mono_chunks_of(s, channels, &mut f),
        InputData::I32(s) => mono_chunks_of(s, channels, &mut f),
        InputData::U64(s) => mono_chunks_of(s, channels, &mut f),
        InputData::I64(s) => mono_chunks_of(s, channels, &mut f),
        InputData::F32(s) => mono_chunks_of(s, channels, &mut f),
        InputData::F64(s) => mono_chunks_of(s, channels, &mut f),
    }
}

fn mono_chunks_of<T: InputSample>(samples: &[T], channels: usize, f: &mut impl FnMut(&[f32])) {
    let mut buf = [0.0f32; CHUNK];
    let mut n = 0;
    let scale = 1.0 / channels as f32;
    for frame in samples.chunks_exact(channels) {
        buf[n] = frame.iter().map(|s| s.to_f32()).sum::<f32>() * scale;
        n += 1;
        if n == CHUNK {
            f(&buf);
            n = 0;
        }
    }
    if n > 0 {
        f(&buf[..n]);
    }
}

/// Streaming linear-interpolation upsampler (one sample of latency).
struct Upsampler {
    /// Input samples per output sample (< 1).
    step: f64,
    /// Next output position: 0 is `prev`, k is the current block's sample k-1.
    pos: f64,
    prev: f32,
}

impl Upsampler {
    /// `None` when no conversion is needed (the rates match).
    fn new(from: u32, to: u32) -> Option<Self> {
        (from != to && from > 0).then(|| Self {
            step: f64::from(from) / f64::from(to),
            pos: 0.0,
            prev: 0.0,
        })
    }

    fn process(&mut self, input: &[f32], mut emit: impl FnMut(f32)) {
        let n = input.len();
        if n == 0 {
            return;
        }
        loop {
            let i = self.pos as usize;
            if i + 1 > n {
                break;
            }
            let frac = (self.pos - i as f64) as f32;
            let a = if i == 0 { self.prev } else { input[i - 1] };
            let b = input[i];
            emit(a + (b - a) * frac);
            self.pos += self.step;
        }
        self.pos -= n as f64;
        self.prev = input[n - 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A system stream that hasn't failed.
    fn healthy() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    fn upsample(from: u32, to: u32, blocks: &[&[f32]]) -> Vec<f32> {
        let mut up = Upsampler::new(from, to).unwrap();
        let mut out = Vec::new();
        for block in blocks {
            up.process(block, |s| out.push(s));
        }
        out
    }

    #[test]
    fn same_rate_needs_no_upsampler() {
        assert!(Upsampler::new(48_000, 48_000).is_none());
    }

    #[test]
    fn upsampling_doubles_and_interpolates_across_blocks() {
        // 1 kHz -> 2 kHz: one sample of latency, midpoints in between, and the
        // result is the same however the input is split into blocks.
        let whole = upsample(1, 2, &[&[1.0, 3.0, 5.0, 7.0]]);
        let split = upsample(1, 2, &[&[1.0, 3.0], &[5.0], &[7.0]]);
        assert_eq!(whole, vec![0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(whole, split);
    }

    #[test]
    fn upsampling_keeps_the_rate_ratio() {
        let input = vec![0.25f32; 44_100];
        let out = upsample(44_100, 48_000, &[&input]);
        assert!((out.len() as i64 - 48_000).abs() <= 2, "{}", out.len());
        assert!(out[10..].iter().all(|&s| (s - 0.25).abs() < 1e-6));
    }

    #[test]
    fn mono_averages_channels_in_chunks() {
        let stereo: Vec<f32> = (0..(CHUNK + 3) * 2)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut sizes = Vec::new();
        mono_chunks(InputData::F32(&stereo), 2, |m| {
            assert!(m.iter().all(|&s| s == 0.5));
            sizes.push(m.len());
        });
        assert_eq!(sizes, vec![CHUNK, 3]);
        let mut got = Vec::new();
        mono_chunks(InputData::I16(&[i16::MAX, i16::MIN]), 1, |m| {
            got.extend_from_slice(m)
        });
        assert!((got[0] - 1.0).abs() < 1e-3 && (got[1] + 1.0).abs() < 1e-3);
    }

    /// A data callback that keeps what the microphone side delivers.
    fn collector() -> (DataCallback, Arc<Mutex<Vec<f32>>>) {
        let delivered = Arc::new(Mutex::new(Vec::<f32>::new()));
        let sink = Arc::clone(&delivered);
        let data: DataCallback = Box::new(move |input: InputData<'_>| {
            if let InputData::F32(s) = input {
                sink.lock().unwrap().extend_from_slice(s);
            }
        });
        (data, delivered)
    }

    /// Delivered frames split into the microphone and system channels.
    fn channels(delivered: &Mutex<Vec<f32>>) -> (Vec<f32>, Vec<f32>) {
        let delivered = delivered.lock().unwrap();
        assert_eq!(delivered.len() % usize::from(CHANNELS), 0, "half a frame");
        let mic = delivered.iter().step_by(2).copied().collect();
        let sys = delivered.iter().skip(1).step_by(2).copied().collect();
        (mic, sys)
    }

    fn mono_format(sample_rate: u32) -> DeviceFormat {
        DeviceFormat {
            sample_rate,
            channels: 1,
            sample_format: SampleFormat::F32,
        }
    }

    /// Each microphone sample goes out with the queued system audio beside
    /// it (silence when none is there), and a queue that trails too far is
    /// trimmed.
    #[test]
    fn microphone_drives_the_frames() {
        let (mut tx, rx) = RingBuffer::<f32>::new(1000);
        let (data, delivered) = collector();
        let mut mic = MicSide::new(mono_format(1000), 1000, rx, data, 8, 2, healthy());

        // System audio for the first 2 of 4 microphone samples, then nothing.
        tx.push(0.1).unwrap();
        tx.push(0.2).unwrap();
        mic.push(InputData::F32(&[0.5, 0.5, 0.5, 0.5]));
        assert_eq!(
            *delivered.lock().unwrap(),
            vec![0.5, 0.1, 0.5, 0.2, 0.5, 0.0, 0.5, 0.0]
        );

        // 20 queued for a 3-sample block: 17 beyond its span (> max lag 8), so
        // the oldest are dropped down to target lag 2 + span 3, and the block
        // takes the oldest of those 5.
        delivered.lock().unwrap().clear();
        for i in 0..20 {
            tx.push(i as f32 / 100.0).unwrap();
        }
        mic.push(InputData::F32(&[0.0, 0.0, 0.0]));
        assert_eq!(channels(&delivered), (vec![0.0; 3], vec![0.15, 0.16, 0.17]));
    }

    /// The two voices stay apart, each at full level: nothing is summed,
    /// attenuated or clipped.
    #[test]
    fn microphone_and_system_audio_stay_separate() {
        let (mut tx, rx) = RingBuffer::<f32>::new(1000);
        let (data, delivered) = collector();
        let mut mic = MicSide::new(mono_format(1000), 1000, rx, data, 100, 2, healthy());
        for s in [0.9, -0.9, 0.9] {
            tx.push(s).unwrap();
        }
        mic.push(InputData::F32(&[0.8, 0.8, -0.8]));
        assert_eq!(
            channels(&delivered),
            (vec![0.8, 0.8, -0.8], vec![0.9, -0.9, 0.9])
        );
    }

    /// The microphone is upsampled to the mixing rate frame by frame, each
    /// frame still paired with one system sample.
    #[test]
    fn an_upsampled_microphone_keeps_whole_frames() {
        let (mut tx, rx) = RingBuffer::<f32>::new(1000);
        let (data, delivered) = collector();
        let mut mic = MicSide::new(mono_format(1), 2, rx, data, 100, 2, healthy());
        for s in [0.1, 0.2, 0.3, 0.4] {
            tx.push(s).unwrap();
        }
        mic.push(InputData::F32(&[1.0, 3.0]));
        assert_eq!(
            channels(&delivered),
            (vec![0.0, 0.5, 1.0, 2.0], vec![0.1, 0.2, 0.3, 0.4])
        );
    }

    /// A long microphone block pairs with an equally long run of queued system
    /// audio: none of it counts as lag, none of it is dropped.
    #[test]
    fn long_blocks_keep_their_system_audio() {
        let (mut tx, rx) = RingBuffer::<f32>::new(1000);
        let (data, delivered) = collector();
        // 1 kHz: max lag 150 ms, target 40 ms; a 200 ms block each side.
        let mut mic = MicSide::new(mono_format(1000), 1000, rx, data, 150, 40, healthy());
        for _ in 0..200 {
            tx.push(0.25).unwrap();
        }
        mic.push(InputData::F32(&[0.0; 200]));
        let (_, sys) = channels(&delivered);
        assert_eq!(sys.len(), 200);
        assert!(sys.iter().all(|&s| s == 0.25), "system audio was dropped");
    }

    #[test]
    fn system_side_converts_to_mono_at_the_mixing_rate() {
        let (tx, mut rx) = RingBuffer::<f32>::new(1000);
        let format = DeviceFormat {
            sample_rate: 1,
            channels: 2,
            sample_format: SampleFormat::F32,
        };
        let mut sys = SysSide::new(format, 2, tx, healthy());
        sys.push(InputData::F32(&[1.0, 0.0, 3.0, 0.0]));
        let mut got = Vec::new();
        while let Ok(s) = rx.pop() {
            got.push(s);
        }
        // Mono [0.5, 1.5] upsampled to [0, 0.25, 0.5, 1.0], at unity gain.
        assert_eq!(got, vec![0.0, 0.25, 0.5, 1.0]);
    }

    /// After the queue runs dry, system audio is held back until the target
    /// lag has built up again, instead of being delivered sample by sample.
    #[test]
    fn a_dry_queue_is_reprimed_before_system_audio_resumes() {
        let (mut tx, rx) = RingBuffer::<f32>::new(1000);
        let (data, delivered) = collector();
        let mut mic = MicSide::new(mono_format(1000), 1000, rx, data, 100, 3, healthy());

        // Below the target (3): nothing is taken yet.
        tx.push(0.25).unwrap();
        mic.push(InputData::F32(&[0.0, 0.0]));
        assert_eq!(channels(&delivered).1, vec![0.0, 0.0]);

        // At the target: system audio starts, from the oldest sample.
        delivered.lock().unwrap().clear();
        tx.push(0.5).unwrap();
        tx.push(0.75).unwrap();
        mic.push(InputData::F32(&[0.0, 0.0, 0.0, 0.0]));
        assert_eq!(channels(&delivered).1, vec![0.25, 0.5, 0.75, 0.0]);

        // Ran dry: one late sample is held until the target is back.
        delivered.lock().unwrap().clear();
        tx.push(0.125).unwrap();
        mic.push(InputData::F32(&[0.0, 0.0]));
        assert_eq!(channels(&delivered).1, vec![0.0, 0.0]);
    }

    /// Once the system stream fails, nothing more of it is delivered: neither
    /// what it queued before, nor what it keeps delivering (PulseAudio moves
    /// a removed source's stream, often onto the microphone itself).
    #[test]
    fn a_failed_system_stream_is_no_longer_delivered() {
        let (tx, rx) = RingBuffer::<f32>::new(1000);
        let (data, delivered) = collector();
        let failed = healthy();
        let mut sys = SysSide::new(mono_format(1000), 1000, tx, Arc::clone(&failed));
        let mut mic = MicSide::new(
            mono_format(1000),
            1000,
            rx,
            data,
            100,
            2,
            Arc::clone(&failed),
        );

        // Healthy: system audio comes through beside the microphone.
        sys.push(InputData::F32(&[0.5, 0.5, 0.5]));
        mic.push(InputData::F32(&[0.0, 0.0]));
        assert_eq!(channels(&delivered), (vec![0.0, 0.0], vec![0.5, 0.5]));

        // Failed: the sample still queued and everything delivered after it
        // are left out; the microphone alone comes through.
        failed.store(true, Ordering::Relaxed);
        delivered.lock().unwrap().clear();
        sys.push(InputData::F32(&[0.5; 8]));
        mic.push(InputData::F32(&[0.125; 4]));
        assert_eq!(channels(&delivered), (vec![0.125; 4], vec![0.0; 4]));
    }

    #[test]
    fn system_failures_are_counted_for_the_app() {
        let before = crate::mixed_system_failures();
        note_system_failure();
        assert!(crate::mixed_system_failures() > before);
    }

    #[test]
    fn mixed_ids_round_trip() {
        let id = crate::mixed_device_id(
            Some("{0.0.1.00000000}.{abc}"),
            Some("Speakers (Realtek(R) Audio)"),
        );
        let spec = id.strip_prefix(crate::MIXED_PREFIX).unwrap();
        assert_eq!(
            crate::split_mixed_spec(spec),
            (
                Some("{0.0.1.00000000}.{abc}"),
                "Speakers (Realtek(R) Audio)"
            )
        );
        let id = crate::mixed_device_id(None, None);
        let spec = id.strip_prefix(crate::MIXED_PREFIX).unwrap();
        assert_eq!(crate::split_mixed_spec(spec), (None, ""));
    }
}
