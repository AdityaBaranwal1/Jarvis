use anyhow::Result;
use hound::{WavReader, WavSpec, WavWriter};
use log::debug;
use std::path::Path;

/// Read a WAV file and return normalised f32 samples. Jarvis: a file with
/// more than one channel (a Mixed recording) is averaged to mono.
pub fn read_wav_samples<P: AsRef<Path>>(file_path: P) -> Result<Vec<f32>> {
    let mut channels = read_wav_channels(file_path)?;
    if channels.len() == 1 {
        return Ok(channels.remove(0));
    }
    let count = channels.len() as f32;
    let frames = channels.first().map_or(0, Vec::len);
    Ok((0..frames)
        .map(|i| channels.iter().map(|channel| channel[i]).sum::<f32>() / count)
        .collect())
}

/// Jarvis: a WAV file's normalised f32 samples, one `Vec` per channel.
pub fn read_wav_channels<P: AsRef<Path>>(file_path: P) -> Result<Vec<Vec<f32>>> {
    let reader = WavReader::open(file_path.as_ref())?;
    let count = usize::from(reader.spec().channels.max(1));
    let mut channels = vec![Vec::with_capacity(reader.len() as usize / count); count];
    for (i, sample) in reader.into_samples::<i16>().enumerate() {
        channels[i % count].push(sample? as f32 / i16::MAX as f32);
    }
    Ok(channels)
}

/// Verify a WAV file by reading it back and checking the sample count
/// (every channel's samples).
pub fn verify_wav_file<P: AsRef<Path>>(file_path: P, expected_samples: usize) -> Result<()> {
    let reader = WavReader::open(file_path.as_ref())?;
    let actual_samples = reader.len() as usize;
    if actual_samples != expected_samples {
        anyhow::bail!(
            "WAV sample count mismatch: expected {}, got {}",
            expected_samples,
            actual_samples
        );
    }
    Ok(())
}

/// Save audio samples as a WAV file
pub fn save_wav_file<P: AsRef<Path>>(file_path: P, samples: &[f32]) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut writer = WavWriter::create(file_path.as_ref(), spec)?;

    // Convert f32 samples to i16 for WAV
    for sample in samples {
        let sample_i16 = (sample * i16::MAX as f32) as i16;
        writer.write_sample(sample_i16)?;
    }

    writer.finalize()?;
    debug!("Saved WAV file: {:?}", file_path.as_ref());
    Ok(())
}

/// Jarvis: save a Mixed recording as a 16 kHz stereo WAV file, the
/// microphone on the left and the system audio on the right (as long as the
/// shorter of the two).
pub fn save_stereo_wav_file<P: AsRef<Path>>(
    file_path: P,
    left: &[f32],
    right: &[f32],
) -> Result<()> {
    let spec = WavSpec {
        channels: 2,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = WavWriter::create(file_path.as_ref(), spec)?;
    for (l, r) in left.iter().zip(right) {
        writer.write_sample((l * i16::MAX as f32) as i16)?;
        writer.write_sample((r * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    debug!("Saved stereo WAV file: {:?}", file_path.as_ref());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_files_keep_their_channels_apart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.wav");
        save_stereo_wav_file(&path, &[0.5, 0.0, -0.5], &[0.0, 0.25, 0.25]).unwrap();
        verify_wav_file(&path, 6).unwrap();

        let channels = read_wav_channels(&path).unwrap();
        assert_eq!(channels.len(), 2);
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
        assert!(near(&channels[0], &[0.5, 0.0, -0.5]), "{:?}", channels[0]);
        assert!(near(&channels[1], &[0.0, 0.25, 0.25]), "{:?}", channels[1]);

        // Read as mono (history retry of an older build, the CLI): averaged.
        let mono = read_wav_samples(&path).unwrap();
        assert!(near(&mono, &[0.25, 0.125, -0.125]), "{mono:?}");
    }

    #[test]
    fn mono_files_read_as_before() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mono.wav");
        save_wav_file(&path, &[0.5, -0.5]).unwrap();
        verify_wav_file(&path, 2).unwrap();
        assert_eq!(read_wav_channels(&path).unwrap().len(), 1);
        let mono = read_wav_samples(&path).unwrap();
        assert!((mono[0] - 0.5).abs() < 1e-3 && (mono[1] + 0.5).abs() < 1e-3);
    }
}
