"""Two-lane QKV ISA with an explicit cross-lane join/store instruction.

This is an isolated research prototype.  The functional ISA still has a
sequential architectural interpretation, while ``join_store`` marks the point
at which both private lane results become observable in shared HBM.
"""

import os
from pathlib import Path
import shutil

from act.taidl import Accelerator
from act.generators import generate_backend, generate_oracle


BUILD_DIR = os.environ.get(
    "ACT_PARALLEL_BUILD_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated"),
)

qkv = Accelerator("QKVParallelJoin", base_dir=BUILD_DIR)

# d0 is TAIDL's implicit shared byte-addressable HBM.
for lane in (0, 1):
    qkv.add_data_model(f"d1_{lane}", [128], [64], "bf16")
    qkv.add_data_model(f"d2_{lane}", [64], [64], "bf16")


def add_lane(lane: int) -> None:
    """Add one private load/compute/move/store instruction family."""

    d1 = f"d1_{lane}"
    d2 = f"d2_{lane}"

    instr = qkv.add_instruction(
        f"load_rm_{lane}", ["n"], ["addr_in", "addr_out"]
    )
    instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])
    instr.set_outputs([[d1, ["@a.addr_out"], ["@c.n"]]])
    instr.add_semantics(f"""
ENTRY load_rm_{lane} {{
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    ROOT %Out0 = bf16[`@c.n`,64] bitcast_convert(%a);
}}
""")

    instr = qkv.add_instruction(
        f"load_cm_{lane}", ["n"], ["addr_in", "addr_out"]
    )
    instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])
    instr.set_outputs([[d1, ["@a.addr_out"], ["@c.n"]]])
    instr.add_semantics(f"""
ENTRY load_cm_{lane} {{
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    %b = bf16[`@c.n`,64] bitcast_convert(%a);
    ROOT %Out0 = bf16[64,`@c.n`] transpose(%b), dimensions={{1,0}};
}}
""")

    instr = qkv.add_instruction(
        f"store_rm_{lane}", ["n"], ["addr_in", "addr_out"]
    )
    instr.set_inputs([[d1, ["@a.addr_in"], ["@c.n"]]])
    instr.set_outputs([["d0", ["@a.addr_out"], ["@c.n * 128"]]])
    instr.add_semantics(f"""
ENTRY store_rm_{lane} {{
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = u8[`@c.n`,64,2] bitcast_convert(%In1);
    ROOT %Out0 = u8[`@c.n * 128`] reshape(%a);
}}
""")

    instr = qkv.add_instruction(
        f"mov_{lane}", ["n"], ["addr_in", "addr_out"]
    )
    instr.set_inputs([[d2, ["@a.addr_in"], ["@c.n"]]])
    instr.set_outputs([[d1, ["@a.addr_out"], ["@c.n"]]])
    instr.add_semantics(f"""
ENTRY mov_{lane} {{
    %In1 = bf16[`@c.n`,64] parameter(0);
    ROOT %Out0 = bf16[`@c.n`,64] copy(%In1);
}}
""")

    instr = qkv.add_instruction(
        f"gemm_{lane}", [], ["addr_1", "addr_2", "addr_out"]
    )
    instr.set_inputs([
        [d1, ["@a.addr_1"], ["64"]],
        [d1, ["@a.addr_2"], ["64"]],
    ])
    instr.set_outputs([[d2, ["@a.addr_out"], ["64"]]])
    instr.add_semantics(f"""
ENTRY gemm_{lane} {{
    %In1 = bf16[64,64] parameter(0);
    %In2 = bf16[64,64] parameter(1);
    ROOT %Out0 = bf16[64,64] dot(%In1, %In2), lhs_contracting_dims={{1}}, rhs_contracting_dims={{0}};
}}
""")

    instr = qkv.add_instruction(f"softmax_{lane}", ["n"], ["addr"])
    instr.set_inputs([[d2, ["@a.addr"], ["@c.n"]]])
    instr.set_outputs([[d2, ["@a.addr"], ["@c.n"]]])
    instr.add_semantics(f"""
ENTRY softmax_{lane} {{
    %In1 = bf16[`@c.n`,64] parameter(0);
    %a = bf16[`@c.n`,64] exponential(%In1);
    %reduced = bf16[`@c.n`] reduce_add(%a), dimensions={{1}};
    %b = bf16[`@c.n`,64] broadcast(%reduced), dimensions={{0}};
    ROOT %Out0 = bf16[`@c.n`,64] divide(%a, %b);
}}
""")


add_lane(0)
add_lane(1)

# A cross-lane rendezvous: consume one complete result from each private d2 and
# write the ordered pair as one contiguous tensor in shared HBM.
instr = qkv.add_instruction("join_store", [], ["addr_0", "addr_1", "addr_out"])
instr.set_inputs([
    ["d2_0", ["@a.addr_0"], ["64"]],
    ["d2_1", ["@a.addr_1"], ["64"]],
])
instr.set_outputs([["d0", ["@a.addr_out"], ["16384"]]])
instr.add_semantics("""
ENTRY join_store {
    %In1 = bf16[64,64] parameter(0);
    %In2 = bf16[64,64] parameter(1);
    %joined = bf16[128,64] concatenate(%In1, %In2), dimensions={0};
    %bytes = u8[128,64,2] bitcast_convert(%joined);
    ROOT %Out0 = u8[16384] reshape(%bytes);
}
""")

generate_oracle(qkv, base_dir=BUILD_DIR)
generate_backend(qkv, base_dir=BUILD_DIR)

# Install the experiment's resource-aware makespan model into the generated
# backend.  ACT imports this Python file at candidate-evaluation time, so no
# backend rebuild is needed after the copy.
cost_model_source = Path(__file__).with_name("resource_schedule.py")
cost_model_target = (
    Path(BUILD_DIR)
    / "targets"
    / qkv.name
    / "backend"
    / "python"
    / "cost"
    / "model.py"
)
shutil.copyfile(cost_model_source, cost_model_target)
print(f"Installed resource-aware cost model at {cost_model_target}")
