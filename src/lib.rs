mod cli;
mod format;
pub mod gguf;
mod hierarchy;
mod html;
pub mod ir;
mod json;
pub mod keras;
mod layout;
mod onnx;
mod proto;
pub mod pytorch;
pub mod safetensors;
pub mod tf_pb;
pub mod tflite;
mod zip_read;
#[cfg(test)]
mod golden;

pub use cli::run;
pub use format::parse_model;
pub use ir::{Model, ParseError};

pub fn graph_page(bytes: &[u8], show_weights: bool) -> Result<String, ParseError> {
    let model = parse_model(bytes)?;
    let scene = layout::layout(&model, show_weights);
    Ok(html::render_html(&model, &scene))
}
