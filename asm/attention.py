import jax.numpy as jnp


def qkv(kernel, api):
    @kernel(
        hbm=32768,    # 32 KB: enough for 3 inputs + 1 output
        input=[
            {'addr': 0, 'shape': (64, 64), 'dtype': jnp.bfloat16},      # Q
            {'addr': 8192, 'shape': (64, 64), 'dtype': jnp.bfloat16},   # K
            {'addr': 16384, 'shape': (64, 64), 'dtype': jnp.bfloat16},  # V
        ],     # allocate the input addresses here
        constant=[],  # if needed, we can add constants here
        output=[
            # O = softmax(Q × K^T) × V
            {'addr': 24576, 'shape': (64, 64), 'dtype': jnp.bfloat16},
        ]     # allocate the output address here
    )
    def qkv_():
        # Kernel implementation goes here

        # Q: HBM → d1[0:64]
        api.load_rm(
            n=64,
            addr_in=0,
            addr_out=0,
        )

        # K transpose: HBM → d1[64:128]
        api.load_cm(
            n=64,
            addr_in=8192,
            addr_out=64,
        )

        # S = Q × K transpose, 결과는 d2[0:64]
        api.gemm(
            addr_1=0,
            addr_2=64,
            addr_out=0,
        )

        # P = softmax(S), d2에서 in-place
        api.softmax(
            n=64,
            addr=0,
        )

        # P: d2[0:64] → d1[0:64]
        api.mov(
            n=64,
            addr_in=0,
            addr_out=0,
        )

        # V: HBM → d1[64:128]
        # 더 이상 필요 없는 K transpose를 덮어씀
        api.load_rm(
            n=64,
            addr_in=16384,
            addr_out=64,
        )

        # O = P × V, 결과는 d2[0:64]
        api.gemm(
            addr_1=0,
            addr_2=64,
            addr_out=0,
        )

        # O: d2[0:64] → d1[0:64]
        api.mov(
            n=64,
            addr_in=0,
            addr_out=0,
        )

        # O: d1 → HBM output
        api.store_rm(
            n=64,
            addr_in=0,
            addr_out=24576,
        )

    return qkv_
