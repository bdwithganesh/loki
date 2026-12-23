//! Isolated multimodal request parsing for the HTTP API: OpenAI `image_url` /
//! `input_image` parts and Anthropic `image` blocks with strict source and
//! size validation. Accepted sources are `data:image/...;base64,...` URLs and
//! local image file paths; remote HTTP(S) URLs are rejected (no SSRF fetch).

use std::io::Read;
use std::path::Path;

use loki_engine::IMAGE_PLACEHOLDER;
use serde_json::Value;

use crate::state::AppState;

/// Maximum images accepted per request.
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Maximum combined encoded image bytes per request (64 MiB).
pub const MAX_TOTAL_IMAGE_BYTES: usize = 64 * 1024 * 1024;

/// Load and validate one image source (data URL or local path) into encoded
/// PNG/JPEG bytes.
pub fn load_image_source(source: &str) -> Result<Vec<u8>, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("image source must not be empty".into());
    }
    let lower = source.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Err(
            "remote image URLs are not supported; use a data: URL or a local image path".into(),
        );
    }
    let bytes = if source.starts_with("data:") {
        loki_formats::decode_data_url(source).map_err(|e| e.to_string())?
    } else if !crate::guard::local_files_allowed() {
        return Err(
            "image file paths are only accepted from this computer; send the image as a data: URL"
                .into(),
        );
    } else {
        let raw_path = source.strip_prefix("file://").unwrap_or(source);
        // Normalize `file:///C:/...` on Windows to `C:/...`.
        let raw_path =
            if raw_path.len() >= 3 && raw_path.starts_with('/') && raw_path.as_bytes()[2] == b':' {
                &raw_path[1..]
            } else {
                raw_path
            };
        let path = Path::new(raw_path);
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("failed to read image file '{}': {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("image path '{}' is not a file", path.display()));
        }
        if meta.len() > loki_formats::vision::MAX_IMAGE_FILE_BYTES as u64 {
            return Err(format!(
                "image file '{}' is {} bytes; limit is {} bytes",
                path.display(),
                meta.len(),
                loki_formats::vision::MAX_IMAGE_FILE_BYTES
            ));
        }
        let cap = loki_formats::vision::MAX_IMAGE_FILE_BYTES;
        let file = std::fs::File::open(path)
            .map_err(|e| format!("failed to read image file '{}': {e}", path.display()))?;
        let mut bytes = Vec::with_capacity(meta.len().min(cap as u64) as usize);
        file.take(cap as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("failed to read image file '{}': {e}", path.display()))?;
        if bytes.len() > cap {
            return Err(format!(
                "image file '{}' exceeds the {cap} byte limit",
                path.display()
            ));
        }
        bytes
    };
    if bytes.len() > loki_formats::vision::MAX_IMAGE_FILE_BYTES {
        return Err(format!(
            "image is {} bytes; limit is {} bytes",
            bytes.len(),
            loki_formats::vision::MAX_IMAGE_FILE_BYTES
        ));
    }
    // Strict validation of format and decoded pixel cap before generation.
    loki_formats::decode_image(&bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn check_request_images(images: &[Vec<u8>]) -> Result<(), String> {
    if images.len() > MAX_IMAGES_PER_REQUEST {
        return Err(format!(
            "at most {MAX_IMAGES_PER_REQUEST} images are supported per request, got {}",
            images.len()
        ));
    }
    let total: usize = images.iter().map(|b| b.len()).sum();
    if total > MAX_TOTAL_IMAGE_BYTES {
        return Err(format!(
            "request images total {total} bytes; limit is {MAX_TOTAL_IMAGE_BYTES} bytes"
        ));
    }
    Ok(())
}

fn image_placeholder() -> String {
    IMAGE_PLACEHOLDER.to_string()
}

/// Extract text and image parts from OpenAI message content. Text parts are
/// concatenated; each image part appends one `U+FFFC` placeholder in order.
pub fn extract_openai_content(
    content: &Option<Value>,
    what: &str,
    images: &mut Vec<Vec<u8>>,
) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for (i, part) in parts.iter().enumerate() {
                let obj = part
                    .as_object()
                    .ok_or_else(|| format!("{what}[{i}]: content parts must be objects"))?;
                let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                    format!("{what}[{i}]: content part is missing a string 'type'")
                })?;
                match kind {
                    "text" | "input_text" | "output_text" => {
                        let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            format!("{what}[{i}]: content part '{kind}' is missing 'text'")
                        })?;
                        out.push_str(text);
                    }
                    "image_url" | "input_image" | "image" => {
                        if images.len() >= MAX_IMAGES_PER_REQUEST {
                            return Err(format!(
                                "{what}[{i}]: at most {MAX_IMAGES_PER_REQUEST} images are supported per request"
                            ));
                        }
                        let source = openai_image_source(obj).ok_or_else(|| {
                            format!(
                                "{what}[{i}]: '{kind}' content part is missing an image URL/path ('image_url.url' or 'image_url')"
                            )
                        })?;
                        let bytes = load_image_source(source)
                            .map_err(|e| format!("{what}[{i}].image_url: {e}"))?;
                        images.push(bytes);
                        out.push_str(&image_placeholder());
                        check_request_images(images)?;
                    }
                    "video_url" | "input_video" | "audio" | "input_audio" => {
                        return Err(format!(
                            "{what}[{i}]: content part type '{kind}' is not supported: this build accepts text and image parts only"
                        ));
                    }
                    other => {
                        return Err(format!(
                            "{what}[{i}]: unsupported content part type '{other}'"
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!(
            "{what} must be a string or an array of content parts"
        )),
    }
}

fn openai_image_source(obj: &serde_json::Map<String, Value>) -> Option<&str> {
    for key in ["image_url", "url"] {
        match obj.get(key) {
            Some(Value::String(s)) => return Some(s.as_str()),
            Some(Value::Object(inner)) => {
                if let Some(Value::String(s)) = inner.get("url") {
                    return Some(s.as_str());
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse one Anthropic `image` content block into image bytes and a `U+FFFC`
/// placeholder.
pub fn anthropic_image_block(
    block: &Value,
    what: &str,
    images: &mut Vec<Vec<u8>>,
) -> Result<String, String> {
    if images.len() >= MAX_IMAGES_PER_REQUEST {
        return Err(format!(
            "{what}: at most {MAX_IMAGES_PER_REQUEST} images are supported per request"
        ));
    }
    let source = block
        .get("source")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{what}: image block is missing 'source'"))?;
    let source_type = source
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{what}: image source is missing 'type'"))?;
    let target = match source_type {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("{what}: base64 image source is missing 'media_type'"))?;
            if !matches!(
                media_type.to_ascii_lowercase().as_str(),
                "image/png" | "image/jpeg" | "image/jpg"
            ) {
                return Err(format!(
                    "{what}: unsupported image media_type '{media_type}' (expected image/png or image/jpeg)"
                ));
            }
            let data = source
                .get("data")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("{what}: base64 image source is missing 'data'"))?;
            let max_encoded = loki_formats::vision::MAX_IMAGE_FILE_BYTES / 3 * 4 + 4;
            if data.len() > max_encoded {
                return Err(format!(
                    "{what}: base64 image data is {} chars; limit is {max_encoded}",
                    data.len()
                ));
            }
            format!("data:{media_type};base64,{data}")
        }
        "url" => source
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{what}: url image source is missing 'url'"))?
            .to_string(),
        other => {
            return Err(format!(
                "{what}: unsupported image source type '{other}' (expected base64 or url)"
            ))
        }
    };
    let bytes = load_image_source(&target).map_err(|e| format!("{what}.source: {e}"))?;
    images.push(bytes);
    check_request_images(images)?;
    Ok(image_placeholder())
}

/// Validate a normalized OpenAI message list's images (count/total size).
pub fn validate_image_list(images: &[Vec<u8>]) -> Result<(), String> {
    check_request_images(images)
}

/// True when the state's loaded engine supports multimodal image input.
pub fn ensure_vision_ready(state: &AppState) -> Result<(), String> {
    let Some(info) = state.model_info() else {
        return Err("model is not ready".into());
    };
    if info.vision.is_none() {
        return Err(
            "image input requires a vision tower: start the server with --mmproj PATH (or set LOKI_MMPROJ)"
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const TINY_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 8, 0, 0, 0, 8, 8, 2,
        0, 0, 0, 75, 109, 41, 220, 0, 0, 0, 108, 73, 68, 65, 84, 120, 218, 13, 201, 65, 1, 0, 48,
        8, 3, 49, 148, 160, 164, 74, 170, 132, 231, 169, 64, 9, 74, 170, 104, 203, 55, 85, 69, 23,
        42, 92, 76, 177, 197, 21, 41, 170, 154, 110, 212, 184, 153, 102, 155, 107, 210, 63, 68, 11,
        9, 139, 17, 43, 78, 68, 63, 76, 27, 25, 155, 49, 107, 206, 196, 63, 134, 30, 52, 120, 152,
        97, 135, 27, 50, 63, 150, 94, 180, 120, 153, 101, 151, 91, 178, 63, 142, 62, 116, 248, 152,
        99, 143, 59, 114, 63, 66, 7, 5, 135, 9, 27, 46, 36, 60, 176, 44, 84, 129, 249, 166, 11,
        121, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    fn base64(data: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            out.push(T[(b[0] >> 2) as usize] as char);
            out.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(T[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(T[(b[2] & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn data_url() -> String {
        format!("data:image/png;base64,{}", base64(TINY_PNG))
    }

    #[test]
    fn load_image_source_accepts_data_url_and_local_file() {
        let url = data_url();
        let bytes = load_image_source(&url).unwrap();
        assert_eq!(bytes, TINY_PNG);

        let path = std::env::temp_dir().join(format!(
            "loki-mm-png-{}-{}.png",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, TINY_PNG).unwrap();
        let from_path = load_image_source(path.to_str().unwrap()).unwrap();
        assert_eq!(from_path, TINY_PNG);
        let file_url = format!("file://{}", path.display());
        assert_eq!(load_image_source(&file_url).unwrap(), TINY_PNG);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_image_source_rejects_remote_oversize_and_invalid() {
        for url in ["http://example.com/a.png", "https://example.com/a.png"] {
            let err = load_image_source(url).unwrap_err();
            assert!(err.contains("remote image URLs are not supported"), "{err}");
        }
        let err = load_image_source("data:text/plain;base64,AAAA").unwrap_err();
        assert!(err.contains("media type"), "{err}");
        let err = load_image_source("data:image/png;base64,AAAA").unwrap_err();
        assert!(err.contains("image"), "{err}");
        let huge = format!(
            "data:image/png;base64,{}",
            "A".repeat(loki_formats::vision::MAX_IMAGE_FILE_BYTES / 3 * 4 + 16)
        );
        let err = load_image_source(&huge).unwrap_err();
        assert!(err.contains("limit"), "{err}");
    }

    #[test]
    fn openai_content_extracts_images_in_order() {
        let mut images = Vec::new();
        let content = Some(json!([
            {"type": "text", "text": "look: "},
            {"type": "image_url", "image_url": {"url": data_url()}},
            {"type": "input_text", "text": " and "},
            {"type": "input_image", "image_url": data_url()}
        ]));
        let text = extract_openai_content(&content, "content", &mut images).unwrap();
        assert_eq!(text, format!("look: {p} and {p}", p = IMAGE_PLACEHOLDER));
        assert_eq!(images.len(), 2);

        let mut images = Vec::new();
        let bad = Some(json!([{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]));
        assert!(extract_openai_content(&bad, "content", &mut images).is_err());
        let mut images = Vec::new();
        let bad = Some(json!([{"type": "video_url", "video_url": {"url": "x"}}]));
        assert!(extract_openai_content(&bad, "content", &mut images).is_err());
        // More than MAX_IMAGES_PER_REQUEST parts is rejected.
        let url = data_url();
        let many: Vec<Value> = (0..=MAX_IMAGES_PER_REQUEST)
            .map(|_| json!({"type": "image_url", "image_url": {"url": url}}))
            .collect();
        let mut images = Vec::new();
        let err =
            extract_openai_content(&Some(Value::Array(many)), "content", &mut images).unwrap_err();
        assert!(err.contains("at most"), "{err}");
        assert!(images.len() <= MAX_IMAGES_PER_REQUEST);
    }

    #[test]
    fn anthropic_image_block_accepts_base64_and_url() {
        let mut images = Vec::new();
        let block = json!({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": base64(TINY_PNG)}
        });
        let marker = anthropic_image_block(&block, "messages[0].content[0]", &mut images).unwrap();
        assert_eq!(marker, IMAGE_PLACEHOLDER);
        assert_eq!(images.len(), 1);

        let block = json!({"type": "image", "source": {"type": "url", "url": data_url()}});
        anthropic_image_block(&block, "messages[0].content[1]", &mut images).unwrap();
        assert_eq!(images.len(), 2);

        let bad = json!({"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": "AA=="}});
        assert!(anthropic_image_block(&bad, "x", &mut Vec::new()).is_err());
        let bad = json!({"type": "image", "source": {"type": "url", "url": "http://x"}});
        assert!(anthropic_image_block(&bad, "x", &mut Vec::new()).is_err());
        let bad = json!({"type": "image"});
        assert!(anthropic_image_block(&bad, "x", &mut Vec::new()).is_err());
    }

    #[test]
    fn openai_chat_messages_carry_placeholders_and_images() {
        let req: crate::openai::ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi "},
                    {"type": "image_url", "image_url": {"url": data_url()}}
                ]
            }]
        }))
        .unwrap();
        let (messages, images) = crate::openai::build_chat_messages_with_images(&req).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(messages[0].content, format!("hi {IMAGE_PLACEHOLDER}"));
    }
}
