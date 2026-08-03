use egg::{Analysis, DidMerge, EGraph, FromOp, FromOpError, Id, Language, LanguageChildren};

use crate::ir::dtype::Dtype;

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Clone)]
pub enum TensorOp {
    // ISA instructions
    LoadRm0(String, [Id; 1]),
    LoadCm0(String, [Id; 1]),
    StoreRm0(String, [Id; 1]),
    StoreCm0(String, [Id; 1]),
    Mov0(String, [Id; 1]),
    Gemm0([Id; 2]),
    Softmax0(String, [Id; 1]),
    LoadRm1(String, [Id; 1]),
    LoadCm1(String, [Id; 1]),
    StoreRm1(String, [Id; 1]),
    StoreCm1(String, [Id; 1]),
    Mov1(String, [Id; 1]),
    Gemm1([Id; 2]),
    Softmax1(String, [Id; 1]),
    // IR operators
    OpAdd([Id; 2]),
    OpBitcvt([Id; 1]),
    OpBroadcast(String, [Id; 1]),
    OpConcat(String, [Id; 2]),
    OpConstant(String),
    OpConvert(String, [Id; 1]),
    OpCopy([Id; 1]),
    OpDivide([Id; 2]),
    OpDot([Id; 2]),
    OpExp([Id; 1]),
    OpEye(String),
    OpOr([Id; 2]),
    OpReduceSum(String, [Id; 1]),
    OpReshape(String, [Id; 1]),
    OpShiftLeft([Id; 2]),
    OpShiftRightLogical([Id; 2]),
    OpSlice(String, [Id; 1]),
    OpXor([Id; 2]),
    OpTranspose(String, [Id; 1]),
    // other
    DetectedConst(String),
    Var(String),
}

impl TensorOp {
    pub fn num_children(&self) -> usize {
        match self {
            TensorOp::LoadRm0(..) => 1,
            TensorOp::LoadCm0(..) => 1,
            TensorOp::StoreRm0(..) => 1,
            TensorOp::StoreCm0(..) => 1,
            TensorOp::Mov0(..) => 1,
            TensorOp::Gemm0(..) => 2,
            TensorOp::Softmax0(..) => 1,
            TensorOp::LoadRm1(..) => 1,
            TensorOp::LoadCm1(..) => 1,
            TensorOp::StoreRm1(..) => 1,
            TensorOp::StoreCm1(..) => 1,
            TensorOp::Mov1(..) => 1,
            TensorOp::Gemm1(..) => 2,
            TensorOp::Softmax1(..) => 1,
            TensorOp::OpAdd(..) => 2,
            TensorOp::OpBitcvt(..) => 1,
            TensorOp::OpBroadcast(..) => 1,
            TensorOp::OpConcat(..) => 2,
            TensorOp::OpConstant(..) => 0,
            TensorOp::OpConvert(..) => 1,
            TensorOp::OpCopy(..) => 1,
            TensorOp::OpDivide(..) => 2,
            TensorOp::OpDot(..) => 2,
            TensorOp::OpExp(..) => 1,
            TensorOp::OpEye(..) => 0,
            TensorOp::OpOr(..) => 2,
            TensorOp::OpReduceSum(..) => 1,
            TensorOp::OpReshape(..) => 1,
            TensorOp::OpShiftLeft(..) => 2,
            TensorOp::OpShiftRightLogical(..) => 2,
            TensorOp::OpSlice(..) => 1,
            TensorOp::OpXor(..) => 2,
            TensorOp::OpTranspose(..) => 1,
            TensorOp::DetectedConst(..) => 0,
            TensorOp::Var(..) => 0,
        }
    }

    pub fn is_detected_const(&self) -> bool {
        match self {
            TensorOp::DetectedConst(_) => true,
            _ => false,
        }
    }

    pub fn set_metadata(&mut self, metadata: Option<String>) {
        match self {
            TensorOp::LoadRm0(data, _) => *data = metadata.expect("LoadRm0 needs metadata!"),
            TensorOp::LoadCm0(data, _) => *data = metadata.expect("LoadCm0 needs metadata!"),
            TensorOp::StoreRm0(data, _) => *data = metadata.expect("StoreRm0 needs metadata!"),
            TensorOp::StoreCm0(data, _) => *data = metadata.expect("StoreCm0 needs metadata!"),
            TensorOp::Mov0(data, _) => *data = metadata.expect("Mov0 needs metadata!"),
            TensorOp::Softmax0(data, _) => *data = metadata.expect("Softmax0 needs metadata!"),
            TensorOp::LoadRm1(data, _) => *data = metadata.expect("LoadRm1 needs metadata!"),
            TensorOp::LoadCm1(data, _) => *data = metadata.expect("LoadCm1 needs metadata!"),
            TensorOp::StoreRm1(data, _) => *data = metadata.expect("StoreRm1 needs metadata!"),
            TensorOp::StoreCm1(data, _) => *data = metadata.expect("StoreCm1 needs metadata!"),
            TensorOp::Mov1(data, _) => *data = metadata.expect("Mov1 needs metadata!"),
            TensorOp::Softmax1(data, _) => *data = metadata.expect("Softmax1 needs metadata!"),
            TensorOp::OpBroadcast(data, _) => {
                *data = metadata.expect("OpBroadcast needs metadata!")
            }
            TensorOp::OpConcat(data, _) => *data = metadata.expect("OpConcat needs metadata!"),
            TensorOp::OpConstant(data) => *data = metadata.expect("OpConstant needs metadata!"),
            TensorOp::OpConvert(data, _) => *data = metadata.expect("OpConvert needs metadata!"),
            TensorOp::OpEye(data) => *data = metadata.expect("OpEye needs metadata!"),
            TensorOp::OpReduceSum(data, _) => {
                *data = metadata.expect("OpReduceSum needs metadata!")
            }
            TensorOp::OpReshape(data, _) => *data = metadata.expect("OpReshape needs metadata!"),
            TensorOp::OpSlice(data, _) => *data = metadata.expect("OpSlice needs metadata!"),
            TensorOp::OpTranspose(data, _) => {
                *data = metadata.expect("OpTranspose needs metadata!")
            }
            _ => (),
        }
    }
}

impl Language for TensorOp {
    type Discriminant = std::mem::Discriminant<Self>;

    fn discriminant(&self) -> Self::Discriminant {
        std::mem::discriminant(self)
    }

    // All variants have a fixed number of children, so if self and other are the same variant,
    // then they must have the same arity.
    fn matches(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }

    fn children(&self) -> &[Id] {
        match self {
            TensorOp::LoadRm0(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::LoadCm0(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::StoreRm0(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::StoreCm0(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::Mov0(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::Gemm0(ids) => LanguageChildren::as_slice(ids),
            TensorOp::Softmax0(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::LoadRm1(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::LoadCm1(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::StoreRm1(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::StoreCm1(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::Mov1(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::Gemm1(ids) => LanguageChildren::as_slice(ids),
            TensorOp::Softmax1(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpAdd(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpBitcvt(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpBroadcast(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpConcat(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpConstant(_) => &[],
            TensorOp::OpConvert(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpCopy(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpDivide(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpDot(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpExp(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpEye(_) => &[],
            TensorOp::OpOr(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpReduceSum(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpReshape(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpShiftLeft(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpShiftRightLogical(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpSlice(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpXor(ids) => LanguageChildren::as_slice(ids),
            TensorOp::OpTranspose(_, ids) => LanguageChildren::as_slice(ids),
            TensorOp::DetectedConst(_) => &[],
            TensorOp::Var(_) => &[],
        }
    }

    fn children_mut(&mut self) -> &mut [Id] {
        match self {
            TensorOp::LoadRm0(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::LoadCm0(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::StoreRm0(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::StoreCm0(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::Mov0(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::Gemm0(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::Softmax0(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::LoadRm1(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::LoadCm1(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::StoreRm1(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::StoreCm1(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::Mov1(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::Gemm1(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::Softmax1(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpAdd(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpBitcvt(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpBroadcast(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpConcat(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpConstant(_) => &mut [],
            TensorOp::OpConvert(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpCopy(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpDivide(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpDot(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpExp(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpEye(_) => &mut [],
            TensorOp::OpOr(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpReduceSum(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpReshape(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpShiftLeft(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpShiftRightLogical(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpSlice(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpXor(ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::OpTranspose(_, ids) => LanguageChildren::as_mut_slice(ids),
            TensorOp::DetectedConst(_) => &mut [],
            TensorOp::Var(_) => &mut [],
        }
    }
}

impl FromOp for TensorOp {
    type Error = FromOpError;

    // define_language picks the first variant where it is possible to parse data into type
    fn from_op(op: &str, children: Vec<Id>) -> Result<Self, Self::Error> {
        match op {
            op if op.split('_').next().unwrap() == "load-rm-0"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::LoadRm0(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "load-cm-0"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::LoadCm0(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "store-rm-0"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::StoreRm0(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "store-cm-0"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::StoreCm0(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "mov-0"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::Mov0(data.to_string(), children))
            }
            op if op == "gemm-0" && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::Gemm0(children))
            }
            op if op.split('_').next().unwrap() == "softmax-0"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::Softmax0(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "load-rm-1"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::LoadRm1(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "load-cm-1"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::LoadCm1(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "store-rm-1"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::StoreRm1(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "store-cm-1"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::StoreCm1(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "mov-1"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::Mov1(data.to_string(), children))
            }
            op if op == "gemm-1" && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::Gemm1(children))
            }
            op if op.split('_').next().unwrap() == "softmax-1"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::Softmax1(data.to_string(), children))
            }
            op if op == "add" && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpAdd(children))
            }
            op if op == "bitcvt"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpBitcvt(children))
            }
            op if op.split('_').next().unwrap() == "broadcast"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpBroadcast(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "concat"
                && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpConcat(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "constant"
                && <[Id; 0] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                Ok(TensorOp::OpConstant(data.to_string()))
            }
            op if op.split('_').next().unwrap() == "convert"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpConvert(data.to_string(), children))
            }
            op if op == "copy" && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpCopy(children))
            }
            op if op == "divide"
                && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpDivide(children))
            }
            op if op == "dot" && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpDot(children))
            }
            op if op == "exponential"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpExp(children))
            }
            op if op.split('_').next().unwrap() == "eye"
                && <[Id; 0] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                Ok(TensorOp::OpEye(data.to_string()))
            }
            op if op == "or" && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpOr(children))
            }
            op if op.split('_').next().unwrap() == "reduce"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpReduceSum(data.to_string(), children))
            }
            op if op.split('_').next().unwrap() == "reshape"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpReshape(data.to_string(), children))
            }
            op if op == "shift-left"
                && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpShiftLeft(children))
            }
            op if op == "shift-right-logical"
                && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpShiftRightLogical(children))
            }
            op if op.split('_').next().unwrap() == "slice"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpSlice(data.to_string(), children))
            }
            op if op == "xor" && <[Id; 2] as LanguageChildren>::can_be_length(children.len()) => {
                let children = <[Id; 2] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpXor(children))
            }
            op if op.split('_').next().unwrap() == "transpose"
                && <[Id; 1] as LanguageChildren>::can_be_length(children.len()) =>
            {
                let data = op.split('_').last().unwrap();
                let children = <[Id; 1] as LanguageChildren>::from_vec(children);
                Ok(TensorOp::OpTranspose(data.to_string(), children))
            }
            op if op.starts_with('?') && children.is_empty() => Ok(TensorOp::Var(op.to_string())),
            _ => Err(FromOpError::new(op, children)),
        }
    }
}

impl std::fmt::Display for TensorOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorOp::LoadRm0(data, _) => write!(f, "load_rm_0[rows='{}']", data),
            TensorOp::LoadCm0(data, _) => write!(f, "load_cm_0[rows='{}']", data),
            TensorOp::StoreRm0(data, _) => write!(f, "store_rm_0[rows='{}']", data),
            TensorOp::StoreCm0(data, _) => write!(f, "store_cm_0[rows='{}']", data),
            TensorOp::Mov0(data, _) => write!(f, "mov_0[rows='{}']", data),
            TensorOp::Gemm0(_) => write!(f, "gemm_0"),
            TensorOp::Softmax0(data, _) => write!(f, "softmax_0[rows='{}']", data),
            TensorOp::LoadRm1(data, _) => write!(f, "load_rm_1[rows='{}']", data),
            TensorOp::LoadCm1(data, _) => write!(f, "load_cm_1[rows='{}']", data),
            TensorOp::StoreRm1(data, _) => write!(f, "store_rm_1[rows='{}']", data),
            TensorOp::StoreCm1(data, _) => write!(f, "store_cm_1[rows='{}']", data),
            TensorOp::Mov1(data, _) => write!(f, "mov_1[rows='{}']", data),
            TensorOp::Gemm1(_) => write!(f, "gemm_1"),
            TensorOp::Softmax1(data, _) => write!(f, "softmax_1[rows='{}']", data),
            TensorOp::OpAdd(_) => write!(f, "add"),
            TensorOp::OpBitcvt(_) => write!(f, "bitcvt"),
            TensorOp::OpBroadcast(data, _) => write!(f, "broadcast[dims='{}']", data),
            TensorOp::OpConcat(data, _) => write!(f, "concat[axis='{}']", data),
            TensorOp::OpConstant(data) => write!(f, "constant[value='{}']", data),
            TensorOp::OpConvert(data, _) => write!(f, "convert[dtype='{}']", data),
            TensorOp::OpCopy(_) => write!(f, "copy"),
            TensorOp::OpDivide(_) => write!(f, "divide"),
            TensorOp::OpDot(_) => write!(f, "dot"),
            TensorOp::OpExp(_) => write!(f, "exponential"),
            TensorOp::OpEye(data) => write!(f, "eye[ttype='{}']", data),
            TensorOp::OpOr(_) => write!(f, "or"),
            TensorOp::OpReduceSum(data, _) => write!(f, "reduce[dims='{}']", data),
            TensorOp::OpReshape(data, _) => write!(f, "reshape[shape='{}']", data),
            TensorOp::OpShiftLeft(_) => write!(f, "shift_left"),
            TensorOp::OpShiftRightLogical(_) => write!(f, "shift_right_logical"),
            TensorOp::OpSlice(data, _) => write!(f, "slice[slice='{}']", data), // e.g., "4:4" for 1D slice, "1:3;4:6" for 2D slice
            TensorOp::OpXor(_) => write!(f, "xor"),
            TensorOp::OpTranspose(data, _) => write!(f, "transpose[perm='{}']", data),
            TensorOp::DetectedConst(id) => write!(f, "DCC[{}]", id),
            TensorOp::Var(v) => write!(f, "Var['{}']", v),
        }
    }
}

// E-class metadata
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub shape: Vec<i32>,
    pub dtype: Dtype,
    pub is_const: bool,
}

impl Default for TensorInfo {
    fn default() -> Self {
        TensorInfo {
            shape: vec![],
            dtype: Dtype::U8,
            is_const: false,
        }
    }
}

impl PartialEq for TensorInfo {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.dtype == other.dtype
    }
}

impl Analysis<TensorOp> for TensorInfo {
    type Data = TensorInfo;

    fn make(_egraph: &mut EGraph<TensorOp, Self>, enode: &TensorOp) -> Self::Data {
        let mut data = TensorInfo::default();
        data.is_const = match enode {
            TensorOp::DetectedConst(_) => true,
            _ => false,
        };
        data
    }

    // TODO: ensure that the two eclasses have the same shape
    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        let x = a.is_const;
        a.is_const |= b.is_const;
        DidMerge(a.is_const != x, false)
    }
}
