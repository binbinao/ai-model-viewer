//! Format-neutral model IR shared by every parser and the renderers.
use crate::proto::ProtoError;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Onnx,
    Safetensors,
    Gguf,
    Tflite,
    Pytorch,
    Tensorflow,
    Keras,
    Hdf5,
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Onnx => "ONNX",
            Self::Safetensors => "Safetensors",
            Self::Gguf => "GGUF",
            Self::Tflite => "TFLite",
            Self::Pytorch => "PyTorch",
            Self::Tensorflow => "TensorFlow",
            Self::Keras => "Keras",
            Self::Hdf5 => "HDF5",
        };
        f.write_str(text)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphKind {
    #[default]
    Operator,
    Module,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    F16,
    Bf16,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
    String,
    C64,
    C128,
    F8E4M3Fn,
    F8E4M3Fnuz,
    F8E5M2,
    F8E5M2Fnuz,
    U4,
    I4,
    Other(String),
}

impl DType {
    pub fn parse(name: &str) -> Self {
        match name {
            "f32" => Self::F32,
            "f64" => Self::F64,
            "f16" => Self::F16,
            "bf16" => Self::Bf16,
            "i8" => Self::I8,
            "u8" => Self::U8,
            "i16" => Self::I16,
            "u16" => Self::U16,
            "i32" => Self::I32,
            "u32" => Self::U32,
            "i64" => Self::I64,
            "u64" => Self::U64,
            "bool" => Self::Bool,
            "string" => Self::String,
            "c64" => Self::C64,
            "c128" => Self::C128,
            "f8e4m3fn" => Self::F8E4M3Fn,
            "f8e4m3fnuz" => Self::F8E4M3Fnuz,
            "f8e5m2" => Self::F8E5M2,
            "f8e5m2fnuz" => Self::F8E5M2Fnuz,
            "u4" => Self::U4,
            "i4" => Self::I4,
            other => Self::Other(other.to_string()),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text: &str = match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::String => "string",
            Self::C64 => "c64",
            Self::C128 => "c128",
            Self::F8E4M3Fn => "f8e4m3fn",
            Self::F8E4M3Fnuz => "f8e4m3fnuz",
            Self::F8E5M2 => "f8e5m2",
            Self::F8E5M2Fnuz => "f8e5m2fnuz",
            Self::U4 => "u4",
            Self::I4 => "i4",
            Self::Other(text) => text.as_str(),
        };
        f.write_str(text)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(i64),
    Symbolic(String),
    Unknown,
}

impl Dim {
    pub fn parse(text: &str) -> Self {
        if text == "?" {
            Self::Unknown
        } else if let Ok(n) = text.parse::<i64>() {
            Self::Fixed(n)
        } else {
            Self::Symbolic(text.to_string())
        }
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::Symbolic(text) => f.write_str(text),
            Self::Unknown => f.write_str("?"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shape(pub Vec<Dim>);

impl Shape {
    pub fn from_text(dims: &[String]) -> Self {
        Self(dims.iter().map(|d| Dim::parse(d)).collect())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts: Vec<String> = self.0.iter().map(|d| d.to_string()).collect();
        f.write_str(&parts.join(","))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Option<Shape>,
}

impl TensorType {
    pub fn new(dtype: DType, shape: Option<Shape>) -> Self {
        Self { dtype, shape }
    }

    /// Opaque display text for values that are not a plain dtype+shape tensor.
    pub fn opaque(text: impl Into<String>) -> Self {
        Self {
            dtype: DType::Other(text.into()),
            shape: None,
        }
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.shape {
            Some(shape) => write!(f, "{}[{}]", self.dtype, shape),
            None => write!(f, "{}", self.dtype),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Attribute {
    pub name: String,
    pub value: String,
}

impl Attribute {
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
        }
    }
}

/// Build the shared metadata list. `opsets` is the already-joined display string.
pub fn model_metadata(
    ir_version: i64,
    opsets: impl Into<String>,
    extra: Vec<Attribute>,
    functions: Vec<Attribute>,
) -> Vec<Attribute> {
    let mut out = vec![
        Attribute::new("ir_version", ir_version.to_string()),
        Attribute::new("opsets", opsets),
    ];
    out.extend(extra);
    out.extend(functions);
    out
}

#[derive(Debug)]
pub struct Model {
    pub format: Format,
    pub producer_name: String,
    pub producer_version: String,
    pub metadata: Vec<Attribute>,
    pub graph: Graph,
}

impl Model {
    pub fn new(
        format: Format,
        producer_name: impl Into<String>,
        producer_version: impl Into<String>,
        metadata: Vec<Attribute>,
        graph: Graph,
    ) -> Self {
        Self {
            format,
            producer_name: producer_name.into(),
            producer_version: producer_version.into(),
            metadata,
            graph,
        }
    }

    pub fn metadata_value(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|a| a.name == key)
            .map(|a| a.value.as_str())
    }

    pub fn metadata_count(&self, key: &str) -> usize {
        self.metadata.iter().filter(|a| a.name == key).count()
    }
}

#[derive(Debug, Default)]
pub struct Graph {
    pub name: String,
    pub doc_string: String,
    pub kind: GraphKind,
    pub nodes: Vec<Node>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    pub initializers: Vec<TensorInfo>,
    pub value_info: Vec<ValueInfo>,
}

#[derive(Debug, Default)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<Attribute>,
    pub metadata: Vec<Attribute>,
}

#[derive(Debug, Clone)]
pub struct ValueInfo {
    pub name: String,
    pub tensor_type: TensorType,
}

impl ValueInfo {
    pub fn type_text(&self) -> String {
        self.tensor_type.to_string()
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub tensor_type: TensorType,
    pub external: bool,
}

impl TensorInfo {
    pub fn type_text(&self) -> String {
        self.tensor_type.to_string()
    }
}

#[derive(Debug)]
pub enum ParseError {
    Proto(ProtoError),
    Message(String),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Proto(err) => write!(f, "{err}"),
            Self::Message(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ParseError {}

impl From<ProtoError> for ParseError {
    fn from(err: ProtoError) -> Self {
        Self::Proto(err)
    }
}
