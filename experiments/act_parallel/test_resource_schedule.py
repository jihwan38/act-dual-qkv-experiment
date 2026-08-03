"""Structural checks for the parallel refinement model."""

from pathlib import Path

from resource_schedule import cost, makespan, parse_assembly, schedule, validate_schedule


HERE = Path(__file__).resolve().parent


def check(path: Path) -> None:
    operations = parse_assembly(path)
    names = [operation.name for operation in operations]

    assert "gemm_0" in names
    assert "gemm_1" in names
    assert names[-1] == "join_store"

    serial = schedule(operations, "serial")
    shared = schedule(operations, "shared")
    private = schedule(operations, "private")

    validate_schedule(serial)
    validate_schedule(shared)
    validate_schedule(private)

    assert makespan(private) <= makespan(shared) < makespan(serial)
    assert cost(str(path)) == makespan(shared)
    print(path.name)
    print(f"  serial makespan:      {makespan(serial)}")
    print(f"  shared-DMA makespan:  {makespan(shared)}")
    print(f"  private-DMA makespan: {makespan(private)}")


if __name__ == "__main__":
    check(HERE / "compiled_two_gemm_join.py")
    check(HERE / "compiled_dual_attention_join.py")
    print("PASS: schedules are dependency-, resource-, and memory-hazard safe.")
