"""Functional test for ACT-generated two-lane attention assembly."""

import os
import sys

import jax.numpy as jnp
import numpy as np


TARGET_DIR = os.environ.get(
    "ACT_PARALLEL_TARGET_DIR",
    "/study/build/targets/QKVParallelJoin",
)
sys.path.insert(0, TARGET_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from oracle.decorator import kernel, set_simulation_backend  # noqa: E402
import oracle.api as api  # noqa: E402
from compiled_dual_attention_join import dual_qkv  # noqa: E402


set_simulation_backend("CPU")


def make_input(multiplier: int, offset: int):
    values = jnp.arange(64 * 64, dtype=jnp.float32).reshape(64, 64)
    values = (((values * multiplier + offset) % 11) - 5) / 64.0
    return values.astype(jnp.bfloat16)


def attention(q, k, v):
    scores = q @ k.T
    scores_exp = jnp.exp(scores)
    row_sum = jnp.sum(scores_exp, axis=1)
    probabilities = scores_exp / row_sum[:, None]
    return probabilities @ v


if __name__ == "__main__":
    executable = dual_qkv(kernel, api)
    _, compile_ms = executable("fsim-compile")()

    q0 = make_input(1, 0)
    k0 = make_input(3, 1)
    v0 = make_input(5, 2)
    q1 = make_input(7, 3)
    k1 = make_input(9, 4)
    v1 = make_input(2, 5)

    outputs, elapsed_ms = executable("fsim")(q0, k0, v0, q1, k1, v1)
    expected = jnp.concatenate(
        (attention(q0, k0, v0), attention(q1, k1, v1)), axis=0
    )
    first_diff = jnp.max(jnp.abs(outputs[0][:64] - expected[:64]))
    second_diff = jnp.max(jnp.abs(outputs[0][64:] - expected[64:]))
    max_diff = jnp.maximum(first_diff, second_diff)

    print(f"Oracle compile time: {compile_ms} ms")
    print(f"Oracle simulation time: {elapsed_ms} ms")
    print(f"Output shape: {outputs[0].shape}")
    print(f"Lane 0 max absolute difference: {first_diff}")
    print(f"Lane 1 max absolute difference: {second_diff}")
    print(f"Max absolute difference: {max_diff}")
    np.testing.assert_allclose(
        np.asarray(outputs[0], dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=1e-2,
        atol=5e-4,
    )
    print("PASS: generated two-lane attention assembly matches the BF16 reference.")
