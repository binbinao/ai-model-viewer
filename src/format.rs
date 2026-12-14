//! Format detection and dispatch: the single bytes -> IR entry point.
use crate::gguf;
use crate::ir::{Model, ParseError};
use crate::keras;
use crate::onnx;
use crate::proto::ProtoError;
use crate::pytorch;
use crate::safetensors;
use crate::tf_pb;
use crate::tflite;
use crate::zip_read;

pub fn parse_model(bytes: &[u8]) -> Result<Model, ParseError> {
    if bytes.is_empty() {
        return Err(ParseError::Message("文件是空的".into()));
    }
    if gguf::looks_like_gguf(bytes) {
        return gguf::parse_gguf(bytes).map_err(ParseError::Message);
    }
    if tflite::looks_like_tflite(bytes) {
        return tflite::parse_tflite(bytes).map_err(ParseError::Message);
    }
    if keras::looks_like_hdf5(bytes) {
        return keras::parse_keras(bytes).map_err(ParseError::Message);
    }
    if zip_read::looks_like_zip(bytes) {
        let entries = zip_read::list_zip_entries(bytes).map_err(ParseError::Message)?;
        if keras::looks_like_keras_zip(&entries) && !pytorch::looks_like_pytorch_zip(&entries) {
            return keras::parse_keras_zip(bytes, &entries).map_err(ParseError::Message);
        }
        return pytorch::parse_pytorch_zip(bytes, &entries).map_err(ParseError::Message);
    }
    if pytorch::looks_like_pt_stream(bytes) {
        return pytorch::parse_pytorch(bytes).map_err(ParseError::Message);
    }
    if safetensors::looks_like_safetensors(bytes) {
        return safetensors::parse_safetensors(bytes).map_err(ParseError::Message);
    }
    if keras::looks_like_keras_json(bytes) {
        return keras::parse_keras(bytes).map_err(ParseError::Message);
    }

    if looks_like_text(bytes) {
        return Err(ParseError::Message(
            "这是文本，不是支持的二进制或 JSON 模型格式".into(),
        ));
    }

    let proto_error: Option<ProtoError> = match onnx::parse_onnx_fields(bytes) {
        Ok((model, true)) => return Ok(model),
        Ok((_, false)) => None,
        Err(err) => Some(err),
    };

    // Try TensorFlow GraphDef / SavedModel (.pb)
    if let Ok(tf_model) = tf_pb::parse_tf_pb(bytes) {
        return Ok(tf_model);
    }
    if let Some(err) = proto_error {
        return Err(err.into());
    }
    Err(ParseError::Message(
        "无法识别模型格式（支持 ONNX、Safetensors、GGUF、TFLite、PyTorch、TensorFlow GraphDef、Keras）".into(),
    ))
}

fn looks_like_text(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(64)];
    head.iter()
        .all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
        && head.windows(3).any(|w| w == b"ir_" || w == b"gra")
}
