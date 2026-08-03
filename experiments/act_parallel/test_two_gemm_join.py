"""Functional test for ACT-generated two-lane GEMM assembly."""

import os
import sys

import jax.numpy as jnp


TARGET_DIR = os.environ.get(
    "ACT_PARALLEL_TARGET_DIR",
    "/study/build/targets/QKVParallelJoin",
)
sys.path.insert(0, TARGET_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from oracle.decorator import kernel, set_simulation_backend  # noqa: E402
import oracle.api as api  # noqa: E402
from compiled_two_gemm_join import two_gemm_concat  # noqa: E402


set_simulation_backend("CPU")


def make_input(multiplier: int, offset: int):
    values = jnp.arange(64 * 64, dtype=jnp.float32).reshape(64, 64)
    values = ((values * multiplier + offset) % 17) - 8
    return values.astype(jnp.bfloat16)


if __name__ == "__main__":
    executable = two_gemm_concat(kernel, api)
    _, compile_ms = executable("fsim-compile")()

    a0 = make_input(1, 0)
    b0 = make_input(3, 1)
    a1 = make_input(5, 2)
    b1 = make_input(7, 3)

    outputs, elapsed_ms = executable("fsim")(a0, b0, a1, b1)
    expected = jnp.concatenate((a0 @ b0, a1 @ b1), axis=0)
    max_diff = jnp.max(jnp.abs(outputs[0] - expected))

    print(f"Oracle compile time: {compile_ms} ms")
    print(f"Oracle simulation time: {elapsed_ms} ms")
    print(f"Output shape: {outputs[0].shape}")
    print(f"Max absolute difference: {max_diff}")
    assert max_diff == 0
    print("PASS: generated lane-0/lane-1 assembly matches the tensor reference.")
