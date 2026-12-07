//! Shared model types. Every format parser produces these.
use crate::proto::ProtoError;
use std::fmt;

#[derive(Debug)]
pub struct Model {
    pub ir_version: i64,
    pub producer_name: String,
    pub producer_version: String,
    pub domain: String,
    pub model_version: i64,
    pub doc_string: String,
    pub opsets: Vec<Opset>,
    pub graph: Graph,
    pub functions: Vec<Function>,
}

#[derive(Debug)]
pub struct Opset {
    pub domain: String,
    pub version: i64,
}

#[derive(Debug)]
pub struct Function {
    pub name: String,
    pub domain: String,
    pub node_count: usize,
}

#[derive(Debug, Default)]
pub struct Graph {
    pub name: String,
    pub doc_string: String,
    pub nodes: Vec<Node>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    pub initializers: Vec<TensorInfo>,
    pub value_info: Vec<ValueInfo>,
}

#[derive(Debug)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<Attribute>,
}

#[derive(Debug, Clone)]
pub struct Attribute {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone)]
pub struct ValueInfo {
    pub name: String,
    pub type_text: String,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub type_text: String,
    pub external: bool,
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
