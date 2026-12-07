//! Characterization goldens at the single bytes -> IR seam.
use crate::cli::render_text;
use crate::parse_model;
use std::path::PathBuf;

type Fixture = (&'static str, fn() -> Vec<u8>);

const CASES: &[Fixture] = &[
    ("onnx", crate::onnx::tiny_model_bytes),
    ("safetensors", crate::safetensors::tiny_safetensors_bytes),
    ("gguf", crate::gguf::tiny_gguf_bytes),
    ("tflite", crate::tflite::tiny_tflite_bytes),
    ("tf_pb", crate::tf_pb::tiny_tf_pb_bytes),
    ("pytorch", crate::pytorch::tiny_pytorch_zip_bytes),
    ("keras", crate::keras::tiny_keras_zip_bytes),
    ("hdf5", crate::keras::tiny_hdf5_bytes),
];

fn assert_snapshot(name: &str, actual: &str, update_var: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("snapshots")
        .join(name);
    if std::env::var_os("GOLDEN_UPDATE").is_some() || std::env::var_os(update_var).is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!("缺少 golden {}: {err}；先运行 GOLDEN_UPDATE=1 cargo test --lib golden", path.display())
    });
    assert_eq!(actual, expected, "golden 不一致: {name}");
}

#[test]
fn ir_and_text_goldens() {
    for (label, bytes) in CASES {
        let model = parse_model(&bytes()).unwrap_or_else(|e| panic!("{label} 解析失败: {e}"));
        assert_snapshot(&format!("{label}.ir.txt"), &format!("{model:#?}"), "IR_GOLDEN_UPDATE");
        assert_snapshot(&format!("{label}.text.txt"), &render_text(&model), "TEXT_GOLDEN_UPDATE");
    }
}

#[test]
fn rejects_unknown_input() {
    let err = parse_model(b"ir_version: 8\ngraph {\n").unwrap_err();
    assert!(err.to_string().contains("文本"), "实际错误: {err}");
}
