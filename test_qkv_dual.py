try:
    import sys

    sys.path.insert(0, "/workspace/targets/QKVDual")
    from oracle.decorator import kernel
    import oracle.api as api

    from oracle.decorator import set_simulation_backend

    set_simulation_backend("CPU")
except Exception as e:
    print(f"Error setting path for QKVDual Oracle: {e}")
    print("Make sure QKVDual.py generated the QKVDual Oracle.")
    raise SystemExit(1)

try:
    import sys

    sys.path.insert(0, "/workspace/asm")
    from compiled_qkv_dual import qkv
except Exception as e:
    print(f"Error importing the compiled QKVDual attention kernel: {e}")
    print("Make sure attention.hlo was compiled to asm/compiled_qkv_dual.py.")
    raise SystemExit(1)


import os
import numpy as np
import jax
import jax.numpy as jnp


DATA_DIR = "/workspace/data/"


def load_bf16_matrix(path, shape):
    """Load raw BF16 bits from a file into a JAX BF16 matrix."""
    np_uint8 = np.fromfile(path, dtype=np.uint8)
    expected_size = shape[0] * shape[1] * 2
    if np_uint8.size != expected_size:
        raise ValueError(
            f"Data in {path} has size {np_uint8.size}, expected {expected_size}"
        )
    np_uint8 = np_uint8.reshape(shape[0], shape[1], 2)
    j_uint8 = jnp.array(np_uint8, dtype=jnp.uint8)
    return jax.lax.bitcast_convert_type(j_uint8, jnp.bfloat16)


if __name__ == "__main__":
    qkv_kernel = qkv(kernel, api)
    _, compile_time = qkv_kernel("fsim-compile")()
    print(f"QKVDual simulation ready in {compile_time}ms")

    q = load_bf16_matrix(os.path.join(DATA_DIR, "Q.dat"), (64, 64))
    k = load_bf16_matrix(os.path.join(DATA_DIR, "K.dat"), (64, 64))
    v = load_bf16_matrix(os.path.join(DATA_DIR, "V.dat"), (64, 64))

    outputs, elapsed = qkv_kernel("fsim")(q, k, v)
    dual_output = outputs[0]
    print(f"QKVDual simulation ran in {elapsed}ms")

    golden = load_bf16_matrix(
        os.path.join(DATA_DIR, "attention.dat"), (64, 64)
    )
    max_diff = jnp.max(jnp.abs(dual_output - golden))
    print(f"Max absolute difference between QKVDual and FPGA golden: {max_diff}")

    if max_diff == 0:
        print("QKVDual output matches the FPGA golden exactly!")
    else:
        print("QKVDual output does not match the FPGA golden.")
        raise SystemExit(1)
