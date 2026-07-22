"""Dual-lane QKV Accelerator ISA Definition.

The off-chip byte-addressable HBM (d0) is shared. Each lane has an
independent primary scratchpad (d1_N), intermediate buffer (d2_N), and a
complete instruction path from load to store.
"""

from act.taidl import Accelerator
from act.generators import generate_oracle, generate_backend


qkv = Accelerator("QKVDual")


# Define Data Models

# d0 is the implicit shared byte-addressable HBM.

# Lane 0
qkv.add_data_model("d1_0", [128], [64], "bf16")
qkv.add_data_model("d2_0", [64], [64], "bf16")

# Lane 1
qkv.add_data_model("d1_1", [128], [64], "bf16")
qkv.add_data_model("d2_1", [64], [64], "bf16")


# Define Lane 0 Instruction Semantics

# (1) load_rm_0: d0 -> d1_0 in row-major format
instr = qkv.add_instruction("load_rm_0", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])
instr.set_outputs([["d1_0", ["@a.addr_out"], ["@c.n"]]])
instr.add_semantics("""
ENTRY load_rm_0 {
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    ROOT %Out0 = bf16[`@c.n`,64] bitcast_convert(%a);
}
""")

# (2) load_cm_0: d0 -> d1_0 with transpose
instr = qkv.add_instruction("load_cm_0", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])
instr.set_outputs([["d1_0", ["@a.addr_out"], ["@c.n"]]])
instr.add_semantics("""
ENTRY load_cm_0 {
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    %b = bf16[`@c.n`,64] bitcast_convert(%a);
    ROOT %Out0 = bf16[64,`@c.n`] transpose(%b), dimensions={1,0};
}
""")

# (3) store_rm_0: d1_0 -> d0 in row-major format
instr = qkv.add_instruction("store_rm_0", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d1_0", ["@a.addr_in"], ["@c.n"]]])
instr.set_outputs([["d0", ["@a.addr_out"], ["@c.n * 128"]]])
instr.add_semantics("""
ENTRY store_rm_0 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = u8[`@c.n`,64,2] bitcast_convert(%In1);
    ROOT %Out0 = u8[`@c.n * 128`] reshape(%a);
}
""")

# (4) store_cm_0: d1_0 -> d0 with transpose
instr = qkv.add_instruction("store_cm_0", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d1_0", ["@a.addr_in"], ["@c.n"]]])
instr.set_outputs([["d0", ["@a.addr_out"], ["@c.n * 128"]]])
instr.add_semantics("""
ENTRY store_cm_0 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = bf16[64,`@c.n`] transpose(%In1), dimensions={1,0};
    %b = u8[64,`@c.n`,2] bitcast_convert(%a);
    ROOT %Out0 = u8[`@c.n * 128`] reshape(%b);
}
""")

# (5) mov_0: d2_0 -> d1_0
instr = qkv.add_instruction("mov_0", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d2_0", ["@a.addr_in"], ["@c.n"]]])
instr.set_outputs([["d1_0", ["@a.addr_out"], ["@c.n"]]])
instr.add_semantics("""
ENTRY mov_0 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    ROOT %Out0 = bf16[`@c.n`,64] copy(%In1);
}
""")

# (6) gemm_0: d1_0 x d1_0 -> d2_0
instr = qkv.add_instruction("gemm_0", [], ["addr_1", "addr_2", "addr_out"])
instr.set_inputs([
    ["d1_0", ["@a.addr_1"], ["64"]],
    ["d1_0", ["@a.addr_2"], ["64"]],
])
instr.set_outputs([["d2_0", ["@a.addr_out"], ["64"]]])
instr.add_semantics("""
ENTRY gemm_0 {
    %In1 = bf16[64,64] parameter(0);
    %In2 = bf16[64,64] parameter(1);
    ROOT %Out0 = bf16[64,64] dot(%In1, %In2), lhs_contracting_dims={1}, rhs_contracting_dims={0};
}
""")

# (7) softmax_0: in-place on d2_0
instr = qkv.add_instruction("softmax_0", ["n"], ["addr"])
instr.set_inputs([["d2_0", ["@a.addr"], ["@c.n"]]])
instr.set_outputs([["d2_0", ["@a.addr"], ["@c.n"]]])
instr.add_semantics("""
ENTRY softmax_0 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = bf16[`@c.n`,64] exponential(%In1);
    %reduced = bf16[`@c.n`] reduce_add(%a), dimensions={1};
    %b = bf16[`@c.n`,64] broadcast(%reduced), dimensions={0};
    ROOT %Out0 = bf16[`@c.n`,64] divide(%a, %b);
}
""")


# Define Lane 1 Instruction Semantics

# (1) load_rm_1: d0 -> d1_1 in row-major format
instr = qkv.add_instruction("load_rm_1", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])
instr.set_outputs([["d1_1", ["@a.addr_out"], ["@c.n"]]])
instr.add_semantics("""
ENTRY load_rm_1 {
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    ROOT %Out0 = bf16[`@c.n`,64] bitcast_convert(%a);
}
""")

# (2) load_cm_1: d0 -> d1_1 with transpose
instr = qkv.add_instruction("load_cm_1", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])
instr.set_outputs([["d1_1", ["@a.addr_out"], ["@c.n"]]])
instr.add_semantics("""
ENTRY load_cm_1 {
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    %b = bf16[`@c.n`,64] bitcast_convert(%a);
    ROOT %Out0 = bf16[64,`@c.n`] transpose(%b), dimensions={1,0};
}
""")

# (3) store_rm_1: d1_1 -> d0 in row-major format
instr = qkv.add_instruction("store_rm_1", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d1_1", ["@a.addr_in"], ["@c.n"]]])
instr.set_outputs([["d0", ["@a.addr_out"], ["@c.n * 128"]]])
instr.add_semantics("""
ENTRY store_rm_1 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = u8[`@c.n`,64,2] bitcast_convert(%In1);
    ROOT %Out0 = u8[`@c.n * 128`] reshape(%a);
}
""")

# (4) store_cm_1: d1_1 -> d0 with transpose
instr = qkv.add_instruction("store_cm_1", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d1_1", ["@a.addr_in"], ["@c.n"]]])
instr.set_outputs([["d0", ["@a.addr_out"], ["@c.n * 128"]]])
instr.add_semantics("""
ENTRY store_cm_1 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = bf16[64,`@c.n`] transpose(%In1), dimensions={1,0};
    %b = u8[64,`@c.n`,2] bitcast_convert(%a);
    ROOT %Out0 = u8[`@c.n * 128`] reshape(%b);
}
""")

# (5) mov_1: d2_1 -> d1_1
instr = qkv.add_instruction("mov_1", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d2_1", ["@a.addr_in"], ["@c.n"]]])
instr.set_outputs([["d1_1", ["@a.addr_out"], ["@c.n"]]])
instr.add_semantics("""
ENTRY mov_1 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    ROOT %Out0 = bf16[`@c.n`,64] copy(%In1);
}
""")

# (6) gemm_1: d1_1 x d1_1 -> d2_1
instr = qkv.add_instruction("gemm_1", [], ["addr_1", "addr_2", "addr_out"])
instr.set_inputs([
    ["d1_1", ["@a.addr_1"], ["64"]],
    ["d1_1", ["@a.addr_2"], ["64"]],
])
instr.set_outputs([["d2_1", ["@a.addr_out"], ["64"]]])
instr.add_semantics("""
ENTRY gemm_1 {
    %In1 = bf16[64,64] parameter(0);
    %In2 = bf16[64,64] parameter(1);
    ROOT %Out0 = bf16[64,64] dot(%In1, %In2), lhs_contracting_dims={1}, rhs_contracting_dims={0};
}
""")

# (7) softmax_1: in-place on d2_1
instr = qkv.add_instruction("softmax_1", ["n"], ["addr"])
instr.set_inputs([["d2_1", ["@a.addr"], ["@c.n"]]])
instr.set_outputs([["d2_1", ["@a.addr"], ["@c.n"]]])
instr.add_semantics("""
ENTRY softmax_1 {
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = bf16[`@c.n`,64] exponential(%In1);
    %reduced = bf16[`@c.n`] reduce_add(%a), dimensions={1};
    %b = bf16[`@c.n`,64] broadcast(%reduced), dimensions={0};
    ROOT %Out0 = bf16[`@c.n`,64] divide(%a, %b);
}
""")


# Generate the dual-lane programming API, functional oracle, and compiler backend.
generate_oracle(qkv)
generate_backend(qkv)
