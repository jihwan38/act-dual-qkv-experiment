# Input file: log.hlo
# Kernel name: qkv
# PII number: 0
# Do not edit!

import jax.numpy as jnp


def qkv(kernel, api):
    @kernel(hbm=32768,
            input=[
                {'addr': 0, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 8192, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 16384, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ],
            constant=[],
            output=[
                {'addr': 24576, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ]
            )
    def qkv_():
        api.load_rm_0(n = 64, addr_in = 0, addr_out = 64)
        api.load_cm_0(n = 64, addr_in = 8192, addr_out = 0)
        api.gemm_0(addr_1 = 64, addr_2 = 0, addr_out = 0)
        api.softmax_0(n = 64, addr = 0)
        api.mov_0(n = 64, addr_in = 0, addr_out = 0)
        api.load_rm_0(n = 64, addr_in = 16384, addr_out = 64)
        api.gemm_0(addr_1 = 0, addr_2 = 64, addr_out = 0)
        api.mov_0(n = 64, addr_in = 0, addr_out = 0)
        api.store_rm_0(n = 64, addr_in = 0, addr_out = 24576)

    return qkv_
