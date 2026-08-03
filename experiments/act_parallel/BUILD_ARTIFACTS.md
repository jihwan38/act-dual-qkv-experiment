# Archived build artifacts

This directory preserves the target-specific evidence needed to inspect the
2026-07-31 ACT parallelism experiments without committing machine-specific
build caches.

## Included in Git

- `build_snapshot/QKV/`: generated baseline QKV Oracle API and the
  target-specific backend tables/sources.
- `build_snapshot/QKVDual/`: generated duplicated-lane QKV Oracle API and the
  target-specific backend tables/sources.
- `build_snapshot/QKVParallelJoin/`: generated two-lane join target Oracle API,
  target-specific backend tables/sources, and installed ACT cost model.
- `build_snapshot/logs/dual_attention/`: the selected dual-attention PII and
  kernel metadata.
- `compiler_log/`: the two-GEMM PII candidates and kernel metadata.
- `compiled_*.py`: selected final ACT-generated assembly kernels.
- `patches/`: exact ACT Backend and ACT Oracle patches used for generation.

The source revisions are documented in `ACT_PARALLELISM_REPORT.md`:

| Component | Revision |
|---|---|
| TAIDL | `d5504237791a9b1e28e2413fbb2216122f8ad25d` (`v2.3`) |
| ACT Oracle | `219afb6a9b1a9947bae6bffbdfbd8000233cf865` (`v2.2`) |
| ACT Backend | `4084778e70022acac290b3cdb11eccf4b39fa372` (`v1.2`) |

## Built binary fingerprints

The native binaries are deliberately not committed because they are tied to
the host architecture, compiler, shared libraries, and container image. Their
recorded fingerprints are:

| Binary | Size | SHA-256 |
|---|---:|---|
| `backends/QKV` | 2,752,504 bytes | `aa939f7dea47165b7f8afaf7b8c1cfad5d76b16889a3c17a18593e27f18f531d` |
| `backends/QKVDual` | 2,856,432 bytes | `eb6b58f6f8a1a435ed270382574cdbd6640209805a31a3cfb6aed493192c7d42` |
| `build/backends/QKVParallelJoin` | 2,838,376 bytes | `83b9fe7fe75274399088431e8493aa2f7230c12ca71067e317f203de2dc9d8b9` |

## Deliberately excluded

- Rust `target/` artifacts
- CMake build trees, object files, and static libraries
- generated Python bytecode (`__pycache__/`)
- native Python extension binaries (`*.so`)
- the three platform-specific backend executables listed above

These files accounted for most of the local 327 MB tutorial `targets/` tree
and 167 MB isolated research `build/` tree. They can be regenerated from the
ISA specifications, pinned source revisions, patches, and commands in
`ACT_PARALLELISM_REPORT.md`.
