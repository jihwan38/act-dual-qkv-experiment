# Input file: dual_attention_extended.hlo
# Kernel name: dual_qkv
# PII number: 0
# Do not edit!

import jax.numpy as jnp


def dual_qkv(kernel, api):
    @kernel(hbm=65536,
            input=[
                {'addr': 0, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 8192, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 16384, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 24576, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 32768, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 40960, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ],
            constant=[],
            output=[
                {'addr': 49152, 'shape': (128, 64), 'dtype': jnp.bfloat16},
            ]
            )
    def dual_qkv_():
        api.load_rm_0(n = 64, addr_in = 0, addr_out = 0)
        api.load_cm_0(n = 64, addr_in = 8192, addr_out = 64)
        api.gemm_0(addr_1 = 0, addr_2 = 64, addr_out = 0)
        api.softmax_0(n = 64, addr = 0)
        api.mov_0(n = 64, addr_in = 0, addr_out = 0)
        api.load_rm_0(n = 64, addr_in = 16384, addr_out = 64)
        api.gemm_0(addr_1 = 0, addr_2 = 64, addr_out = 0)
        api.load_rm_1(n = 64, addr_in = 24576, addr_out = 64)
        api.load_cm_1(n = 64, addr_in = 32768, addr_out = 0)
        api.gemm_1(addr_1 = 64, addr_2 = 0, addr_out = 0)
        api.softmax_1(n = 64, addr = 0)
        api.mov_1(n = 64, addr_in = 0, addr_out = 64)
        api.load_rm_1(n = 64, addr_in = 40960, addr_out = 0)
        api.gemm_1(addr_1 = 64, addr_2 = 0, addr_out = 0)
        api.join_store(addr_0 = 0, addr_1 = 0, addr_out = 49152)

    return dual_qkv_
