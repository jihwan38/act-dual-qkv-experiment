"""Resource/hazard model for ACT's generated lane-specific assembly.

The ACT backend emits a sequential Python command stream.  This module asks a
separate question: if those commands are non-blocking submissions to private
lane engines, which operations may overlap without changing the sequential
architectural result?

The default latencies are illustrative units, not measured hardware cycles.
The correctness-relevant parts are the reconstructed memory slices, RAW/WAR/WAW
edges, and unit-capacity resource checks.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable


CALL_RE = re.compile(r"\bapi\.(?P<name>[a-zA-Z0-9_]+)\((?P<args>[^)]*)\)")
ARG_RE = re.compile(r"(?P<name>[a-zA-Z0-9_]+)\s*=\s*(?P<value>-?[0-9]+)")
LANE_RE = re.compile(r"_(?P<lane>[0-9]+)$")


LATENCY = {
    "load_rm": 4,
    "load_cm": 4,
    "store_rm": 4,
    "gemm": 16,
    "softmax": 8,
    "mov": 2,
    "join_store": 4,
}


@dataclass(frozen=True)
class Access:
    memory: str
    start: int
    end: int
    mode: str  # "R" or "W"

    def overlaps(self, other: "Access") -> bool:
        return (
            self.memory == other.memory
            and self.start < other.end
            and other.start < self.end
        )


@dataclass
class Operation:
    index: int
    name: str
    base: str
    lane: int | None
    args: dict[str, int]
    duration: int
    accesses: list[Access]
    predecessors: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class ScheduledOperation:
    operation: Operation
    start: int
    finish: int
    resources: tuple[str, ...]


def _base_and_lane(name: str) -> tuple[str, int | None]:
    if name == "join_store":
        return name, None
    match = LANE_RE.search(name)
    if not match:
        raise ValueError(f"Unsupported non-lane instruction: {name}")
    return name[: match.start()], int(match.group("lane"))


def _accesses(base: str, lane: int | None, args: dict[str, int]) -> list[Access]:
    if base in {"load_rm", "load_cm"}:
        n = args["n"]
        return [
            Access("d0", args["addr_in"], args["addr_in"] + 128 * n, "R"),
            Access(f"d1_{lane}", args["addr_out"], args["addr_out"] + n, "W"),
        ]
    if base == "store_rm":
        n = args["n"]
        return [
            Access(f"d1_{lane}", args["addr_in"], args["addr_in"] + n, "R"),
            Access("d0", args["addr_out"], args["addr_out"] + 128 * n, "W"),
        ]
    if base == "gemm":
        return [
            Access(f"d1_{lane}", args["addr_1"], args["addr_1"] + 64, "R"),
            Access(f"d1_{lane}", args["addr_2"], args["addr_2"] + 64, "R"),
            Access(f"d2_{lane}", args["addr_out"], args["addr_out"] + 64, "W"),
        ]
    if base == "softmax":
        n = args["n"]
        interval = (args["addr"], args["addr"] + n)
        return [
            Access(f"d2_{lane}", *interval, "R"),
            Access(f"d2_{lane}", *interval, "W"),
        ]
    if base == "mov":
        n = args["n"]
        return [
            Access(f"d2_{lane}", args["addr_in"], args["addr_in"] + n, "R"),
            Access(f"d1_{lane}", args["addr_out"], args["addr_out"] + n, "W"),
        ]
    if base == "join_store":
        return [
            Access("d2_0", args["addr_0"], args["addr_0"] + 64, "R"),
            Access("d2_1", args["addr_1"], args["addr_1"] + 64, "R"),
            Access("d0", args["addr_out"], args["addr_out"] + 16384, "W"),
        ]
    raise ValueError(f"Unsupported instruction: {base}")


def parse_assembly(path: str | Path) -> list[Operation]:
    operations: list[Operation] = []
    for line in Path(path).read_text().splitlines():
        match = CALL_RE.search(line)
        if not match:
            continue
        name = match.group("name")
        args = {
            item.group("name"): int(item.group("value"))
            for item in ARG_RE.finditer(match.group("args"))
        }
        base, lane = _base_and_lane(name)
        operations.append(
            Operation(
                index=len(operations),
                name=name,
                base=base,
                lane=lane,
                args=args,
                duration=LATENCY[base],
                accesses=_accesses(base, lane, args),
            )
        )
    if not operations:
        raise ValueError(f"No api instruction calls found in {path}")
    add_memory_dependencies(operations)
    return operations


def _has_hazard(left: Operation, right: Operation) -> bool:
    return any(
        first.overlaps(second) and (first.mode == "W" or second.mode == "W")
        for first in left.accesses
        for second in right.accesses
    )


def add_memory_dependencies(operations: list[Operation]) -> None:
    """Preserve every sequential RAW, WAR, and WAW slice conflict."""
    for later_index, later in enumerate(operations):
        for earlier in operations[:later_index]:
            if _has_hazard(earlier, later):
                later.predecessors.add(earlier.index)


def resources_for(operation: Operation, dma: str) -> tuple[str, ...]:
    if dma not in {"serial", "shared", "private"}:
        raise ValueError(f"Unknown DMA/resource model: {dma}")
    if dma == "serial":
        return ("global_serial_engine",)

    lane = operation.lane
    if operation.base in {"load_rm", "load_cm", "store_rm"}:
        dma_resource = "dma_shared" if dma == "shared" else f"dma_{lane}"
        return (dma_resource, f"d1_port_{lane}")
    if operation.base == "gemm":
        return (f"gemm_{lane}", f"d1_port_{lane}", f"d2_port_{lane}")
    if operation.base == "softmax":
        return (f"softmax_{lane}", f"d2_port_{lane}")
    if operation.base == "mov":
        return (f"move_{lane}", f"d1_port_{lane}", f"d2_port_{lane}")
    if operation.base == "join_store":
        output_dma = "dma_shared" if dma == "shared" else "dma_output"
        return (output_dma, "join", "d2_port_0", "d2_port_1")
    raise ValueError(operation.base)


def schedule(operations: list[Operation], dma: str) -> list[ScheduledOperation]:
    """Greedy ASAP list scheduling under dependency and resource capacity."""
    by_index = {operation.index: operation for operation in operations}
    unscheduled = set(by_index)
    scheduled: dict[int, ScheduledOperation] = {}
    resource_free: dict[str, int] = {}

    while unscheduled:
        ready = [
            by_index[index]
            for index in unscheduled
            if by_index[index].predecessors <= scheduled.keys()
        ]
        if not ready:
            raise ValueError("Dependency cycle detected")

        candidates = []
        for operation in ready:
            resources = resources_for(operation, dma)
            dependency_time = max(
                (scheduled[index].finish for index in operation.predecessors),
                default=0,
            )
            resource_time = max((resource_free.get(r, 0) for r in resources), default=0)
            candidates.append((max(dependency_time, resource_time), operation.index, operation, resources))

        start, _, operation, resources = min(candidates, key=lambda item: (item[0], item[1]))
        finish = start + operation.duration
        item = ScheduledOperation(operation, start, finish, resources)
        scheduled[operation.index] = item
        unscheduled.remove(operation.index)
        for resource in resources:
            resource_free[resource] = finish

    result = list(scheduled.values())
    result.sort(key=lambda item: (item.start, item.operation.index))
    validate_schedule(result)
    return result


def validate_schedule(items: Iterable[ScheduledOperation]) -> None:
    items = list(items)
    by_index = {item.operation.index: item for item in items}

    for item in items:
        for predecessor in item.operation.predecessors:
            if by_index[predecessor].finish > item.start:
                raise AssertionError(
                    f"Dependency overlap: {predecessor} -> {item.operation.index}"
                )

    for position, left in enumerate(items):
        for right in items[position + 1 :]:
            overlaps_in_time = left.start < right.finish and right.start < left.finish
            if not overlaps_in_time:
                continue
            if set(left.resources) & set(right.resources):
                raise AssertionError(
                    f"Resource overlap: {left.operation.name}, {right.operation.name}"
                )
            if _has_hazard(left.operation, right.operation):
                raise AssertionError(
                    f"Memory hazard overlap: {left.operation.name}, {right.operation.name}"
                )


def makespan(items: Iterable[ScheduledOperation]) -> int:
    return max((item.finish for item in items), default=0)


def cost(path: str) -> int:
    """ACT-compatible cost hook for a shared-DMA, two-lane target."""
    return makespan(schedule(parse_assembly(path), dma="shared"))


def _print_schedule(items: list[ScheduledOperation]) -> None:
    print("start finish  instruction       resources")
    for item in items:
        print(
            f"{item.start:>5} {item.finish:>6}  "
            f"{item.operation.name:<16}  {','.join(item.resources)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("assembly")
    parser.add_argument(
        "--dma", choices=("serial", "shared", "private"), default="shared"
    )
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    items = schedule(parse_assembly(args.assembly), args.dma)
    if args.details:
        _print_schedule(items)
    print(f"resource model: {args.dma}")
    print(f"illustrative makespan: {makespan(items)}")


if __name__ == "__main__":
    main()
