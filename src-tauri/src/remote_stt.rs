//! Optional remote speech-to-text over an OpenAI-compatible API
//! (`POST {base_url}/audio/transcriptions`, multipart `file` + `model` [+ `language`],
//! JSON `{"text": ...}`; `/audio/translations` when Translate to English is on).
//!
//! Off by default. When it is on and a base URL is set, the recorded utterance (16 kHz mono)
//! is sent as a PCM16 WAV; on any error the caller falls back to the local model, so dictation
//! keeps working when the server is unreachable (or has no translations endpoint).

use crate::audio_toolkit::constants::WHISPER_SAMPLE_RATE;
use crate::settings::AppSettings;
use anyhow::{anyhow, Result};
use std::sync::OnceLock;
use std::time::Duration;

const DEFAULT_MODEL: &str = "whisper-1";

/// One client for the warm-up and the real request, so the request reuses the
/// connection the warm-up opened (idle connections are kept 30 s). As in
/// `llm_client`, a server on this machine gets a client that ignores the system
/// proxy (reqwest has no loopback bypass of its own).
fn client(base_url: &str) -> Result<&'static reqwest::Client> {
    static PROXIED: OnceLock<reqwest::Client> = OnceLock::new();
    static DIRECT: OnceLock<reqwest::Client> = OnceLock::new();
    let direct = crate::llm_client::is_loopback(base_url.trim());
    let cell = if direct { &DIRECT } else { &PROXIED };
    if let Some(client) = cell.get() {
        return Ok(client);
    }
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .pool_idle_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(15));
    if direct {
        builder = builder.no_proxy();
    }
    let client = builder.build()?;
    Ok(cell.get_or_init(|| client))
}

/// True when remote transcription is switched on and has somewhere to go.
pub fn is_configured(settings: &AppSettings) -> bool {
    settings.remote_stt_enabled && !settings.remote_stt_base_url.trim().is_empty()
}

/// `https://host/v1` (with or without a trailing slash) -> `https://host/v1/audio/transcriptions`.
pub fn transcriptions_url(base_url: &str) -> String {
    format!(
        "{}/audio/transcriptions",
        base_url.trim().trim_end_matches('/')
    )
}

/// `https://host/v1` -> `https://host/v1/audio/translations` (speech in any
/// language -> English text).
pub fn translations_url(base_url: &str) -> String {
    format!(
        "{}/audio/translations",
        base_url.trim().trim_end_matches('/')
    )
}

/// The language to ask the server for: the selected one as an ISO-639-1 style
/// primary subtag (`en-US` -> `en`, `zh-Hans` -> `zh`), or `None` in auto mode.
pub fn request_language(settings: &AppSettings) -> Option<String> {
    let selected = settings.selected_language.trim();
    if selected.is_empty() || selected == "auto" {
        return None;
    }
    let base = selected.split(['-', '_']).next().unwrap_or(selected);
    (!base.is_empty()).then(|| base.to_ascii_lowercase())
}

/// `https://host/v1` -> `https://host/v1/models` (used to warm the connection while recording).
pub fn models_url(base_url: &str) -> String {
    format!("{}/models", base_url.trim().trim_end_matches('/'))
}

/// The URL to request. With an API key set, credentials in the base URL are
/// dropped: reqwest would send them as a second (Basic) `Authorization`
/// header next to the Bearer one, and servers reject the pair.
fn request_url(url: String, api_key: &str) -> String {
    if api_key.is_empty() {
        return url;
    }
    match reqwest::Url::parse(&url) {
        Ok(mut parsed) if !parsed.username().is_empty() || parsed.password().is_some() => {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.to_string()
        }
        _ => url,
    }
}

/// Mono f32 samples in [-1, 1] -> a 16-bit PCM WAV file.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// multipart/form-data body with `model`, `response_format`, `language` (when
/// given) and the WAV as `file`.
fn multipart_body(boundary: &str, model: &str, language: Option<&str>, wav: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav.len() + 512);
    let mut fields = vec![("model", model), ("response_format", "json")];
    if let Some(language) = language {
        fields.push(("language", language));
    }
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

/// Send the utterance to the configured server and return the raw transcript
/// (English text when Translate to English is on: the translations endpoint
/// takes no language, it detects the spoken one).
pub async fn transcribe(settings: &AppSettings, samples: &[f32]) -> Result<String> {
    let translate = settings.translate_to_english;
    let url = if translate {
        translations_url(&settings.remote_stt_base_url)
    } else {
        transcriptions_url(&settings.remote_stt_base_url)
    };
    let language = if translate {
        None
    } else {
        request_language(settings)
    };
    let model = match settings.remote_stt_model.trim() {
        "" => DEFAULT_MODEL,
        m => m,
    };
    let wav = encode_wav_pcm16(samples, WHISPER_SAMPLE_RATE);
    let audio_secs = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
    // Generous enough for a slow CPU server, short enough that a dead one falls back quickly.
    let timeout = Duration::from_secs_f64(8.0 + audio_secs * 0.5);
    let boundary = format!(
        "jarvis-{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );

    let key = settings.remote_stt_api_key.trim();
    let url = request_url(url, key);
    let mut request = client(&settings.remote_stt_base_url)?
        .post(&url)
        .timeout(timeout)
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(multipart_body(&boundary, model, language.as_deref(), &wav));
    if !key.is_empty() {
        request = request.bearer_auth(key);
    }

    // Errors are logged: name the endpoint without any credentials or query
    // in its URL (reqwest's own errors would print it whole).
    let endpoint = crate::llm_client::sanitized_url_for_log(&url);
    let response = request
        .send()
        .await
        .map_err(|e| anyhow!("request to {endpoint} failed: {}", e.without_url()))?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(anyhow!("{} from {endpoint}", error_reason(status, &body)));
    }
    let json: serde_json::Value = response
        .json()
        .await
        .map_err(|e| anyhow!("unreadable response from {endpoint}: {}", e.without_url()))?;
    json.get("text")
        .and_then(|t| t.as_str())
        .map(|t| t.trim().to_string())
        .ok_or_else(|| anyhow!("response from {endpoint} has no \"text\" field"))
}

/// OpenAI-style `error.type` / `error.code` values worth logging. Anything
/// else is left out: a server may put an echoed credential in those fields.
const KNOWN_ERROR_IDS: &[&str] = &[
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "rate_limit_error",
    "server_error",
    "api_error",
    "overloaded_error",
    "invalid_api_key",
    "insufficient_quota",
    "model_not_found",
    "rate_limit_exceeded",
    "invalid_file_format",
    "unsupported_file",
    "file_too_large",
];

/// A failed request's reason, for the log: the status, plus the error's
/// `type` / `code` when they are among [`KNOWN_ERROR_IDS`]. Never the
/// server's own text, which may echo a credential back.
fn error_reason(status: reqwest::StatusCode, body: &str) -> String {
    let ids: Vec<&'static str> = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|json| json.get("error").cloned())
        .map(|error| {
            ["type", "code"]
                .iter()
                .filter_map(|key| error.get(*key)?.as_str())
                .filter_map(|id| KNOWN_ERROR_IDS.iter().copied().find(|known| *known == id))
                .collect()
        })
        .unwrap_or_default();
    if ids.is_empty() {
        status.to_string()
    } else {
        format!("{status} ({})", ids.join(", "))
    }
}

/// Open the TCP + TLS connection while the user is still talking (saves a round trip or two).
pub async fn prewarm(settings: &AppSettings) {
    let Ok(client) = client(&settings.remote_stt_base_url) else {
        return;
    };
    let key = settings.remote_stt_api_key.trim();
    let mut request = client
        .get(request_url(models_url(&settings.remote_stt_base_url), key))
        .timeout(Duration::from_secs(5));
    if !key.is_empty() {
        request = request.bearer_auth(key);
    }
    // Read the reply on HTTP/1.x so the connection is pooled for the request.
    if let Ok(response) = request.send().await {
        crate::llm_client::drain_for_reuse(response).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::get_default_settings;

    /// Live check against a real server; skipped by default. Run with
    /// `JARVIS_STT_URL=https://host/v1 JARVIS_STT_KEY=... JARVIS_STT_WAV=<16 kHz mono wav>
    ///  cargo test --lib remote_stt -- --ignored`.
    #[test]
    #[ignore]
    fn transcribes_against_a_live_server() {
        let mut settings = get_default_settings();
        settings.remote_stt_enabled = true;
        settings.remote_stt_base_url = std::env::var("JARVIS_STT_URL")
            .expect("JARVIS_STT_URL")
            .into();
        settings.remote_stt_api_key =
            crate::settings::SecretString::new(std::env::var("JARVIS_STT_KEY").unwrap_or_default());
        if let Ok(model) = std::env::var("JARVIS_STT_MODEL") {
            settings.remote_stt_model = model;
        }
        let samples = crate::audio_toolkit::read_wav_samples(
            std::env::var("JARVIS_STT_WAV").expect("JARVIS_STT_WAV"),
        )
        .expect("read wav");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let started = std::time::Instant::now();
        rt.block_on(prewarm(&settings));
        let warm = started.elapsed();
        let started = std::time::Instant::now();
        let text = rt
            .block_on(transcribe(&settings, &samples))
            .expect("transcribe");
        println!(
            "warm-up {:?}, transcribe {:?} for {:.2}s of audio: {:?}",
            warm,
            started.elapsed(),
            samples.len() as f64 / 16000.0,
            text
        );
        assert!(!text.trim().is_empty());

        // A wrong key must be an error (the caller then falls back to local).
        settings.remote_stt_api_key = crate::settings::SecretString::new("wrong-key");
        assert!(rt.block_on(transcribe(&settings, &samples)).is_err());
    }

    #[test]
    fn remote_stt_is_off_by_default() {
        let settings = get_default_settings();
        assert!(!settings.remote_stt_enabled);
        assert!(!is_configured(&settings));
    }

    #[test]
    fn needs_a_base_url_as_well_as_the_switch() {
        let mut settings = get_default_settings();
        settings.remote_stt_enabled = true;
        assert!(!is_configured(&settings));
        settings.remote_stt_base_url = "https://stt.example/v1".into();
        assert!(is_configured(&settings));
    }

    #[test]
    fn builds_endpoint_urls() {
        assert_eq!(
            transcriptions_url("https://stt.example/v1/"),
            "https://stt.example/v1/audio/transcriptions"
        );
        assert_eq!(
            transcriptions_url(" https://stt.example/v1 "),
            "https://stt.example/v1/audio/transcriptions"
        );
        assert_eq!(
            models_url("http://127.0.0.1:8000/v1"),
            "http://127.0.0.1:8000/v1/models"
        );
    }

    #[test]
    fn an_api_key_replaces_url_credentials() {
        let with_creds = "http://user:pass@127.0.0.1:8000/v1/audio/transcriptions";
        // A key goes in the Bearer header, so the URL must not add a Basic one.
        assert_eq!(
            request_url(with_creds.into(), "sk-key"),
            "http://127.0.0.1:8000/v1/audio/transcriptions"
        );
        assert_eq!(
            request_url("http://user@127.0.0.1:8000/v1/models".into(), "sk-key"),
            "http://127.0.0.1:8000/v1/models"
        );
        // Without a key, the URL's credentials are the only ones: keep them.
        assert_eq!(request_url(with_creds.into(), ""), with_creds);
        // Nothing to strip, or not a URL: left untouched.
        assert_eq!(
            request_url("https://stt.example/v1/models".into(), "sk-key"),
            "https://stt.example/v1/models"
        );
        assert_eq!(request_url("not a url".into(), "sk-key"), "not a url");
    }

    #[test]
    fn encodes_a_valid_pcm16_wav() {
        let wav = encode_wav_pcm16(&[0.0, 1.0, -1.0, 2.0], 16000);
        assert_eq!(wav.len(), 44 + 8);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 8);
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16000);
        assert_eq!(&wav[36..40], b"data");
        let s: Vec<i16> = wav[44..]
            .chunks(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(s, vec![0, i16::MAX, -i16::MAX, i16::MAX]); // out-of-range input is clamped
    }

    #[test]
    fn multipart_body_has_all_parts() {
        let body = multipart_body("b", "m1", None, b"WAV");
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("name=\"model\"\r\n\r\nm1\r\n"));
        assert!(text.contains("name=\"response_format\"\r\n\r\njson\r\n"));
        assert!(!text.contains("name=\"language\""));
        assert!(text.contains("filename=\"audio.wav\""));
        assert!(text.ends_with("WAV\r\n--b--\r\n"));

        let body = multipart_body("b", "m1", Some("de"), b"WAV");
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("name=\"language\"\r\n\r\nde\r\n"));
    }

    #[test]
    fn sends_the_selected_language_as_a_primary_subtag() {
        let mut settings = get_default_settings();
        settings.selected_language = "auto".into();
        assert_eq!(request_language(&settings), None);
        settings.selected_language = "en-US".into();
        assert_eq!(request_language(&settings).as_deref(), Some("en"));
        settings.selected_language = "zh-Hans".into();
        assert_eq!(request_language(&settings).as_deref(), Some("zh"));
        settings.selected_language = "de".into();
        assert_eq!(request_language(&settings).as_deref(), Some("de"));
    }

    #[test]
    fn builds_the_translations_url() {
        assert_eq!(
            translations_url("https://stt.example/v1/"),
            "https://stt.example/v1/audio/translations"
        );
    }

    #[test]
    fn error_reasons_keep_identifiers_but_not_server_text() {
        let unauthorized = reqwest::StatusCode::UNAUTHORIZED;
        let body = r#"{"error":{"message":"Incorrect API key provided: sk-secret-123","type":"invalid_request_error","code":"invalid_api_key"}}"#;
        let reason = error_reason(unauthorized, body);
        assert_eq!(
            reason,
            "401 Unauthorized (invalid_request_error, invalid_api_key)"
        );
        assert!(!reason.contains("sk-secret"));
        // Anything not on the list is left out: an echoed credential in
        // either field (bare or in prose), or no JSON at all.
        for echoed in [
            r#"{"error":{"type":"invalid_request_error","code":"sk-secret-123"}}"#,
            r#"{"error":{"type":"sk-secret-123","code":"invalid_api_key"}}"#,
            r#"{"error":{"type":"bad key sk-secret-123","code":null}}"#,
        ] {
            let reason = error_reason(unauthorized, echoed);
            assert!(!reason.contains("sk-secret"), "{reason}");
        }
        assert_eq!(
            error_reason(
                unauthorized,
                r#"{"error":{"type":"sk-secret-123","code":"sk-secret-456"}}"#
            ),
            "401 Unauthorized"
        );
        assert_eq!(
            error_reason(
                reqwest::StatusCode::BAD_GATEWAY,
                "<html>sk-secret-123</html>"
            ),
            "502 Bad Gateway"
        );
    }

    #[test]
    fn local_servers_bypass_the_proxy() {
        // Same rule as llm_client's providers.
        assert!(crate::llm_client::is_loopback("http://127.0.0.1:8000/v1"));
        assert!(crate::llm_client::is_loopback("http://localhost:8000/v1"));
        assert!(!crate::llm_client::is_loopback("https://stt.example/v1"));
    }
}
