# Input file: log.hlo
# Kernel name: single_gemm
# PII number: 10
# Do not edit!

import jax.numpy as jnp


def single_gemm(kernel, api):
    @kernel(hbm=24576,
            input=[
                {'addr': 0, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 8192, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ],
            constant=[],
            output=[
                {'addr': 16384, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ]
            )
    def single_gemm_():
        api.load_rm_0(n = 64, addr_in = 0, addr_out = 64)
        api.load_rm_0(n = 64, addr_in = 8192, addr_out = 0)
        api.gemm_0(addr_1 = 64, addr_2 = 0, addr_out = 0)
        api.mov_0(n = 64, addr_in = 0, addr_out = 0)
        api.store_rm_0(n = 64, addr_in = 0, addr_out = 16384)

    return single_gemm_
