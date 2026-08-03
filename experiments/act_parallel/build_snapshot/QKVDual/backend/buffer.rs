use crate::ir::egraph::TensorOp;

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Buffer {
    HBM,
    D1_0,
    D2_0,
    D1_1,
    D2_1,
    ANY,
}

impl std::fmt::Display for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Buffer::HBM => write!(f, "HBM"),
            Buffer::D1_0 => write!(f, "D1_0"),
            Buffer::D2_0 => write!(f, "D2_0"),
            Buffer::D1_1 => write!(f, "D1_1"),
            Buffer::D2_1 => write!(f, "D2_1"),
            Buffer::ANY => panic!("Buffer::ANY does not have a string representation"),
        }
    }
}

// Return buffer assignment for an instruction enode.
// Returns Some(vec![out_buf, in_buf1, in_buf2, ...]) or None if not applicable.
pub fn buffer_assignment(en: &TensorOp) -> Option<Vec<Buffer>> {
    match en {
        TensorOp::LoadRm0(_, _) => Some(vec![Buffer::D1_0, Buffer::HBM]),
        TensorOp::LoadCm0(_, _) => Some(vec![Buffer::D1_0, Buffer::HBM]),
        TensorOp::StoreRm0(_, _) => Some(vec![Buffer::HBM, Buffer::D1_0]),
        TensorOp::StoreCm0(_, _) => Some(vec![Buffer::HBM, Buffer::D1_0]),
        TensorOp::Mov0(_, _) => Some(vec![Buffer::D1_0, Buffer::D2_0]),
        TensorOp::Gemm0(_) => Some(vec![Buffer::D2_0, Buffer::D1_0, Buffer::D1_0]),
        TensorOp::Softmax0(_, _) => Some(vec![Buffer::D2_0, Buffer::D2_0]),
        TensorOp::LoadRm1(_, _) => Some(vec![Buffer::D1_1, Buffer::HBM]),
        TensorOp::LoadCm1(_, _) => Some(vec![Buffer::D1_1, Buffer::HBM]),
        TensorOp::StoreRm1(_, _) => Some(vec![Buffer::HBM, Buffer::D1_1]),
        TensorOp::StoreCm1(_, _) => Some(vec![Buffer::HBM, Buffer::D1_1]),
        TensorOp::Mov1(_, _) => Some(vec![Buffer::D1_1, Buffer::D2_1]),
        TensorOp::Gemm1(_) => Some(vec![Buffer::D2_1, Buffer::D1_1, Buffer::D1_1]),
        TensorOp::Softmax1(_, _) => Some(vec![Buffer::D2_1, Buffer::D2_1]),
        TensorOp::OpSlice(_, _) => Some(vec![Buffer::ANY, Buffer::ANY]),
        TensorOp::OpConcat(_, _) => Some(vec![Buffer::ANY, Buffer::ANY, Buffer::ANY]),
        TensorOp::DetectedConst(_) => Some(vec![Buffer::HBM]),
        TensorOp::Var(_) => Some(vec![Buffer::HBM]),
        _ => None,
    }
}
