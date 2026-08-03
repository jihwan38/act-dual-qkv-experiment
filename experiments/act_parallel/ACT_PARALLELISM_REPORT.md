# ACT 병렬 가속기 정합성 연구

검증일: 2026-07-31

## 1. 결론

핵심 결론은 다음 세 문장이다.

1. **ACT로 복수 lane이 보이는 ISA를 기술하고, 한 workload의 독립 branch를 서로 다른 lane 명령으로 컴파일하는 것은 가능하다.** 두 GEMM과 두 attention 전체에서 이를 실제로 확인했다.
2. **현재 ACT가 생성하는 것은 여전히 순차 instruction stream이다.** lane 0과 lane 1 명령이 모두 등장한다는 사실만으로 동시 실행이나 속도 향상이 증명되지는 않는다.
3. **가장 정합적인 확장법은 현재 순차 semantics를 functional specification으로 보존하고, 그 결과로 직렬화 가능한 resource-aware parallel schedule을 refinement로 추가하는 것이다.** 이 방식이면 기존 ACT의 functional soundness를 재사용하면서 병렬 실행의 별도 정합성을 증명할 수 있다.

따라서 질문별 답은 다음과 같다.

| 질문 | 판정 |
|---|---|
| 두 개의 private scratchpad/compute lane을 ISA에 표현할 수 있는가? | 가능. 별도 data model과 lane별 opcode로 표현했다. |
| ACT가 두 lane을 모두 쓰는 assembly를 만들 수 있는가? | 가능. 명시적 cross-lane `join_store`를 추가하자 성공했다. |
| stock ACT가 명령의 시작 cycle과 resource를 정해 주는가? | 아니다. memory-pressure용 topological order만 만든다. |
| stock assembly가 동시 실행을 명시하는가? | 아니다. 순서대로 나열된 Python API 호출이다. |
| cost model만 바꾸면 병렬 semantics가 생기는가? | 아니다. 후보의 예상 makespan을 평가할 수 있을 뿐이다. |
| 현재 Oracle이 NPU timing을 검증하는가? | 아니다. ISA functional semantics를 XLA CPU/GPU에서 실행한다. |
| 기존 이론을 버리지 않고 병렬성을 추가할 수 있는가? | 가능. conflict-serializable parallel refinement로 추가하면 된다. |

## 2. 조사한 공식 버전

2026-07-31에 각 공식 저장소의 `master`를 다시 fetch했다. 현재 `master`는 실험에 사용한 release tag와 정확히 같은 commit이었다.

| Repository | 현재 master/tag | Commit |
|---|---|---|
| [TAIDL](https://github.com/act-compiler/taidl) | v2.3 | `d5504237791a9b1e28e2413fbb2216122f8ad25d` |
| [ACT Oracle](https://github.com/act-compiler/act-oracle) | v2.2 | `219afb6a9b1a9947bae6bffbdfbd8000233cf865` |
| [ACT Backend](https://github.com/act-compiler/act-backend) | v1.2 | `4084778e70022acac290b3cdb11eccf4b39fa372` |

즉 아래 분석은 오래된 tutorial snapshot만의 문제가 아니라, 확인 시점의 공개 공식 구현에도 해당한다.

## 3. 논문 이론이 보장하는 범위

근거 논문은 [ACT 논문](https://arxiv.org/abs/2510.09932)의 §3, §6, §7, §8이다.

### 3.1 Assembly는 순차 stream으로 정의된다

논문 §3.4는 assembly를 다음과 같이 정의한다.

```text
ASM = stream of concrete instructions + constant tensor
```

Def. 3.8의 최종 memory state도 다음 순차 합성이다.

```text
M_N = E(instr_N) o ... o E(instr_1) o E(instr_0)(M_0)
```

따라서 논문의 soundness/completeness theorem이 직접 보장하는 대상은 **순차 instruction stream의 functional result**다. 시작 시간, latency, issue width, 실행 unit capacity, overlap은 이 정의에 없다.

### 3.2 Instruction도 한 번의 memory-state transformation이다

Def. 3.4--3.6에서 concrete instruction은 input slice를 읽고, tensor computation을 수행하고, 한 output slice를 갱신하는 deterministic state transformation으로 모델링된다.

```text
M --E(instruction)--> M'
```

이는 functional ISA를 기술하기에는 충분하지만 다음을 구분하지 않는다.

- operand를 issue 시점에 읽는지 실행 중에 읽는지
- 결과가 어느 cycle에 visible해지는지
- 어느 GEMM/SFU/DMA unit을 점유하는지
- 두 instruction이 동시에 실행될 수 있는지

### 3.3 논문의 “scheduling”은 cycle scheduling이 아니다

§6 Module 4의 topological ordering은 intermediate tensor의 live range와 memory pressure를 줄이기 위한 순서다. §6.2의 CSP4도 topological instruction number를 이용해 live range를 계산한다.

즉 현재 scheduling의 목적은 다음이다.

```text
data dependency를 지키면서 scratchpad allocation이 성공할 순서를 찾기
```

다음 문제를 풀지는 않는다.

```text
어느 instruction을 몇 cycle에 어느 execution unit에서 실행할지 찾기
```

논문의 related work도 pipelined processor의 critical-path list scheduling과 ACT의 topological ordering을 다른 문제로 명시한다.

### 3.4 Cost model의 역할

§8은 cycle simulator, analytical model, learned model을 cost hook으로 사용할 수 있다고 설명한다. 그러나 cost model은 이미 생성된 **순차 assembly 후보를 평가하고 선택**한다.

```text
candidate assembly -> cost(assembly) -> best candidate 선택
```

따라서 resource-aware cost model은 “이 순차 command stream을 비동기 hardware가 실행하면 예상 makespan이 얼마인가”를 계산할 수는 있지만, 그 자체로 parallel assembly semantics나 dependency constraint를 만들지는 않는다.

## 4. 공식 구현 감사

### 4.1 TAIDL에는 resource/timing 필드가 없다

현재 `Instruction`에는 computation/address attributes, constraints, data model, functional cost/update, input/output, semantics AST가 있다. resource, capacity, latency, initiation interval, issue/complete event는 없다.

관련 구현:

- `/home/jihwan38/act-parallel-study/upstream/taidl/taidl/instruction.py`
- `/home/jihwan38/act-parallel-study/upstream/taidl/taidl/accelerator.py`

따라서 `d1_0`, `gemm_0` 같은 이름은 ACT 입장에서 단지 서로 다른 buffer/opcode다. 그것이 물리적으로 동시에 실행 가능한 unit이라는 의미는 자동으로 생기지 않는다.

### 4.2 Backend scheduler는 memory-pressure topological DFS다

`scheduler.cc`는 extended Sethi-Ullman cost를 계산하고 DFS topological order를 반환한다.

관련 구현:

- `/home/jihwan38/act-parallel-study/upstream/act-backend/act_backend/generic/cpp/malloc/src/scheduler.cc`

start time, latency, resource capacity 변수는 없다.

### 4.3 Emitter는 순차 호출을 한 줄씩 출력한다

`emitter.cc`의 핵심은 다음 loop다.

```cpp
for (auto *instr : instructions) {
    outfile << "api." << instr->str() << std::endl;
}
```

관련 구현:

- `/home/jihwan38/act-parallel-study/upstream/act-backend/act_backend/generic/cpp/malloc/src/emitter.cc`

bundle, timestamp, lane queue, event, barrier metadata가 출력되지 않는다.

### 4.4 Oracle은 functional simulator다

`fsim-compile`은 concrete assembly의 instruction semantics를 하나의 HLO module로 만들고 XLA executable로 compile한다. `fsim`은 input을 byte-addressed HBM tensor에 넣고 executable을 실행한다.

관련 구현:

- `/home/jihwan38/act-parallel-study/upstream/act-oracle/taidl_to/generic/decorator.py`

CPU wall time은 functional simulation 실행 시간이지 NPU cycle이나 두 lane의 overlap 시간이 아니다.

### 4.5 이번 실험에서 드러난 구현 제약

1. Generic `concat`은 output과 두 input이 같은 storage여야 한다. 따라서 `d2_0` 결과와 `d2_1` 결과를 generic concat으로 직접 합칠 수 없다.
2. Backend metadata/emitter는 output 하나만 지원한다.
3. `concatenate`는 TAIDL grammar/template 일부에는 있었지만 Oracle visitor와 backend rewrite operator mapping이 완결되어 있지 않았다.
4. Full dual-attention은 fast extractor가 후보를 찾지 못했고, 기본 slow-extractor cutoff 15를 넘었다.
5. Backend C++ instruction representation은 singular `Tensor *y`를 중심으로 되어 있어 TAIDL surface의 output list가 end-to-end multi-result를 뜻하지 않는다.
6. Address generator는 각 input/output의 첫 번째 address/size expression만 사용한다. lane을 multi-dimensional buffer의 추가 address dimension으로 넣는 방식은 현재 generator 수정 없이는 안전하지 않다.

이 때문에 현 버전에서는 lane dimension 하나를 추가하는 것보다 **private data model과 opcode family를 명시적으로 복제하는 방식**이 더 확실하다.

## 5. 실험 구조

### 5.1 Target architecture 가정

```text
Shared:
  d0: byte-addressed HBM

Lane 0:
  d1_0, d2_0
  load_rm_0, load_cm_0, gemm_0, softmax_0, mov_0

Lane 1:
  d1_1, d2_1
  load_rm_1, load_cm_1, gemm_1, softmax_1, mov_1

Join:
  join_store(d2_0 result, d2_1 result) -> shared d0
```

`join_store`는 두 lane의 최종 결과가 모두 준비된 뒤 하나의 `bf16[128,64]` output으로 합쳐 저장하는 명시적 rendezvous다.

이는 유일한 hardware 설계가 아니라 현재 backend의 single-output 제약을 우회하는 최소 실험 장치다. Backend가 tuple/multiple root output과 lane별 `store_rm`을 end-to-end 지원한다면 두 결과를 서로 다른 HBM output에 독립 저장하고, join을 runtime event로만 둘 수도 있다.

ISA specification:

- [QKVParallelJoin.py](./QKVParallelJoin.py)

### 5.2 왜 join instruction이 필요한가

원래 `QKVDual`로 다음 graph를 먼저 시도했다.

```text
dot(A0, B0) --+
               +-- concatenate -> output
dot(A1, B1) --+
```

Instruction-selection 후보는 나왔지만 generic concat은 두 child를 같은 target buffer에 두었다. 실제 PII에는 다음과 같은 후보가 생겼다.

```text
D2_0[64,64] gemm_0
D2_0[64,64] gemm_0
D2_0[128,64] concat
```

또는 두 branch 모두 lane 1에 놓였다. `gemm_0`과 `gemm_1` 결과를 직접 잇는 후보는 generic concat의 same-storage 조건 때문에 나오지 않았다.

명시적 `join_store`는 buffer signature를 다음처럼 만든다.

```text
input 0: d2_0[64 rows]
input 1: d2_1[64 rows]
output : d0[16384 bytes]
```

이 signature가 compiler에게 branch 0과 branch 1을 서로 다른 lane에 놓아야 함을 알려 준다.

## 6. 필요한 최소 공식 코드 패치

격리된 공식 clone은 `/home/jihwan38/act-parallel-study/upstream`에 있다.

재현 가능한 patch 파일도 함께 보존했다.

- [ACT Backend patch](./patches/act-backend-parallel-prototype.patch)
- [ACT Oracle patch](./patches/act-oracle-concatenate.patch)

### 6.1 Backend concatenate rewrite mapping

`act-backend/act_backend/isel_ir2isa_rewrites_txt_generator.py`

```python
'concatenate': 'concat_?'
```

TAIDL semantics token은 `concatenate`인데 기존 mapping은 `concat`만 처리했다.

### 6.2 Oracle two-input concatenate code generation

수정 파일:

- `act-oracle/taidl_to/oracle_visitor.py`
- `act-oracle/taidl_to/templates/templates.txt`

두 input location과 `dimensions`를 HLO `concatenate(a, b)`로 생성하도록 연결했다.

### 6.3 연구용 extractor 범위 확대

`act-backend/act_backend/generic/src/lib.rs`

```text
TIME_LIMIT:          10 s -> 60 s
SLOW_LIMIT_CUTOFF:  15   -> 28
```

이 변경은 새 semantics가 아니라 탐색 범위만 늘린다. Full dual-attention의 첫 유효 후보는 extraction limit 21에서 약 15.0초에 발견되었다. 다음 limit 22 탐색이 한 번의 호출 안에서 timeout을 넘겨 총 compile wall time은 약 101.7초였다. 이는 현재 extractor의 multi-branch scalability 문제가 실재함을 보여 준다.

## 7. 컴파일 결과

### 7.1 독립 GEMM 두 개

입력 graph:

- [two_gemm_concat.hlo](./two_gemm_concat.hlo)

ACT 생성 assembly:

- [compiled_two_gemm_join.py](./compiled_two_gemm_join.py)

핵심 instruction stream:

```text
load_rm_0
load_rm_0
gemm_0
load_rm_1
load_rm_1
gemm_1
join_store
```

두 branch가 실제로 서로 다른 lane opcode와 private buffer를 사용한다.

Functional test:

- [test_two_gemm_join.py](./test_two_gemm_join.py)

결과:

```text
output shape = (128, 64)
max absolute difference = 0
PASS
```

### 7.2 Dual attention 전체

입력 graph:

- [dual_attention.hlo](./dual_attention.hlo)

ACT 생성 assembly:

- [compiled_dual_attention_join.py](./compiled_dual_attention_join.py)

결과 배치:

```text
attention(Q0,K0,V0) -> load/gemm/softmax/mov/gemm family 0
attention(Q1,K1,V1) -> load/gemm/softmax/mov/gemm family 1
both final d2 values -> join_store
```

Functional test:

- [test_dual_attention_join.py](./test_dual_attention_join.py)

재실행 결과:

```text
output shape = (128, 64)
lane 0 max absolute difference = 0.000190735
lane 1 max absolute difference = 0.000118256
PASS under rtol=1e-2, atol=5e-4
```

차이는 BF16 reduction ordering 수준이다. 이 테스트는 각 output half를 독립 JAX attention 식과 각각 비교하므로 lane 순서가 뒤바뀌거나 한 lane의 결과가 복제된 경우도 잡는다.

## 8. Parallel refinement 실험

ACT의 순차 assembly에서 concrete read/write slice를 복원하는 별도 모델을 작성했다.

- [resource_schedule.py](./resource_schedule.py)
- [test_resource_schedule.py](./test_resource_schedule.py)

모델이 수행하는 일:

1. `api.*` instruction과 concrete address를 parsing한다.
2. 각 instruction의 d0/d1/d2 read/write interval을 복원한다.
3. 원래 순서에서 발생하는 모든 RAW, WAR, WAW conflict를 dependency edge로 만든다.
4. lane별 GEMM/softmax/move engine과 DMA capacity를 적용한다.
5. ASAP list schedule을 만든다.
6. 동시에 실행되는 모든 instruction pair에 대해 resource와 memory hazard가 겹치지 않는지 검사한다.

예시 latency unit:

```text
load/store = 4
gemm       = 16
softmax    = 8
mov        = 2
join       = 4
```

이 수치는 측정값이 아니며 schedule 구조를 비교하기 위한 예시다.

검증 결과:

| Workload | 완전 직렬 | 두 lane + shared DMA | 두 lane + private DMA |
|---|---:|---:|---:|
| two GEMM | 52 | 36 | 28 |
| dual attention | 112 | 62 | 54 |

모든 schedule은 다음 검사를 통과했다.

```text
dependency safe
unit-capacity resource safe
RAW/WAR/WAW slice-hazard safe
```

shared-DMA dual-attention 예시는 다음처럼 overlap된다.

```text
time  8..24: lane0 gemm_0  || lane1 input DMA
time 16..32: lane1 gemm_1  || lane0 gemm/softmax path
time 24..32: lane0 softmax || lane0 V DMA
time 32..40: lane1 softmax || lane0 mov/final gemm
time 34..50: lane0 gemm_0  || lane1 softmax/mov
time 42..58: lane1 gemm_1
time 58..62: join_store barrier/output
```

ACT의 Python cost hook에도 같은 `cost(path) -> int` 함수를 연결했다. Two-GEMM compile에서 기존 line-count cost 대신 resource-aware cost `36`이 실제 backend log에 사용되는 것을 확인했다.

중요한 해석:

> 이 결과는 concrete assembly에 충돌 없는 overlapping schedule이 존재함을 증명한다. 실제 NPU가 그 schedule대로 동작하거나 112/62의 성능을 낸다는 증명은 아니다.

## 9. 병렬 실행 정합성의 최소 형식

기존 functional ISA를 유지하고 다음 timing/resource 정보를 추가한다.

```text
Resources R
capacity(r)        각 resource의 동시 사용 가능 수
uses(instr, r)     instruction의 resource demand
latency(instr)     start부터 completion까지 시간
start(instr)       schedule이 정할 시작 시간
finish(instr)      start + latency
```

### 9.1 Dependency constraint

producer `i`의 결과를 consumer `j`가 읽는다면:

```text
finish(i) <= start(j)
```

### 9.2 Memory hazard constraint

두 instruction의 concrete slice가 겹치고 하나 이상이 write라면 원래 순서를 보존한다.

```text
RAW, WAR, WAW conflict i -> j:
finish(i) <= start(j)
```

Read/read overlap은 functional conflict가 아니다.

### 9.3 Resource capacity constraint

모든 시간 `t`와 resource `r`에 대해:

```text
sum(uses(i,r) for active i at t) <= capacity(r)
```

shared DMA면 두 lane load가 같은 capacity-1 resource를 사용한다. Private DMA면 `dma_0`, `dma_1`을 별개 resource로 둔다.

### 9.4 Refinement lemma

다음 조건을 둔다.

- 모든 instruction semantics가 deterministic하다.
- read/write slice가 완전하게 알려져 있다.
- hidden state도 memory/resource effect에 포함한다.
- 동시에 실행되는 instruction 사이에는 read-write/write-write conflict가 없다.
- conflict가 있는 pair는 ACT의 원래 순서대로 실행한다.

그러면 parallel schedule에서 순서를 제거한 pair는 서로 commute한다. 따라서 parallel execution은 원래 ACT 순차 stream과 같은 final memory state를 만든다.

```text
Exec_parallel(schedule, M0)
  = Exec_sequential(ACT_assembly, M0)
  = graph_output
```

두 번째 등식은 기존 ACT soundness가 담당하고, 첫 번째 등식만 새 parallel-refinement verifier가 담당한다.

이것이 기존 theorem을 가장 적게 건드리면서 병렬성을 추가하는 방법이다.

## 10. 실제 hardware에 요구되는 조건

현재 생성 assembly가 속도 향상을 내려면 hardware/runtime가 다음 중 하나를 제공해야 한다.

1. lane별 non-blocking command queue
2. VLIW/issue bundle
3. dependency/event를 받는 command processor
4. 하나의 coarse instruction 내부에서 수행되는 hidden parallelism

반대로 각 `api.*` command가 완료될 때까지 다음 command가 시작되지 않는 blocking machine이면, lane 이름이 두 개여도 실행은 직렬이고 speedup은 없다.

또한 다음 microarchitecture 정보를 반드시 확정해야 한다.

- HBM DMA가 lane별인지 shared인지
- d1/d2가 실제로 독립 bank/port인지
- GEMM과 softmax가 동시에 동작 가능한 별도 unit인지
- `join_store`가 두 completion을 기다리는 barrier인지
- instruction이 읽는 시점과 결과가 visible해지는 시점
- cache/coherence 또는 hidden accumulator state가 있는지

## 11. 권장 구현 단계

### 단계 A: 안전한 MVP — post-allocation parallelizer

현재 ACT core와 theorem을 그대로 둔다.

```text
HLO
 -> stock ACT sequential compile/address allocation
 -> concrete read/write slice 복원
 -> RAW/WAR/WAW DAG 생성
 -> resource-aware scheduling
 -> schedule verifier
 -> lane queue/bundle emitter
```

장점:

- 구현 변경이 작다.
- 기존 ACT 결과와 직렬화 가능하므로 functional soundness를 재사용한다.
- 이미 할당된 동일 주소 때문에 생기는 conflict를 자동으로 dependency로 바꾸므로 안전하다.

한계:

- 순차 allocation이 같은 scratchpad 영역을 재사용하면 불필요한 dependency가 생길 수 있다.
- 따라서 sound하지만 parallel schedule에 대해서는 complete하지 않다.

### 단계 B: 완전한 resource-aware ACT

TAIDL/ACT core에 다음을 추가한다.

#### TAIDL

```text
Resource(name, capacity)
instruction.resources
instruction.latency
instruction.initiation_interval
read/write visibility event
```

#### PII/backend IR

- instruction별 resource demand 유지
- concrete memory effect 유지
- hidden state effect 유지

#### CP-SAT

- `start_i`, `finish_i` 변수
- dependency precedence
- resource `NoOverlap`/`Cumulative`
- concrete slice hazard ordering
- time-based tensor live interval
- address allocation과 scheduling의 공동 최적화

현재 CSP4의 topological-number live range를 실제 시간 interval로 확장해야 한다.

#### Emitter

다음 중 target hardware ABI에 맞는 형식을 출력한다.

```text
per-lane command streams + events
VLIW bundles
(instruction, start_time) schedule
sequential non-blocking enqueue stream + barriers
```

#### Oracle/validator

두 검증기를 분리하는 편이 안전하다.

```text
functional Oracle: final tensor 값 검증
timing/resource simulator: latency, capacity, event, bandwidth 검증
```

Functional Oracle가 timing까지 담당한다고 간주하면 안 된다.

## 12. 가능한 세 가지 연구 주장

### 주장 A — 이미 증명됨

> ACT의 현재 ISA abstraction을 이용해 shared HBM과 private storage/compute path를 가진 dual-lane accelerator를 모델링하고, 독립 attention branch를 서로 다른 lane instruction family로 컴파일할 수 있다.

근거:

- generated dual-lane assembly
- generated Oracle functional test
- current official release/master source audit

### 주장 B — 모델 수준에서 증명됨

> 생성된 concrete assembly는 명시한 resource architecture 아래에서 conflict-serializable overlapping schedule을 가진다.

근거:

- concrete slice RAW/WAR/WAW reconstruction
- resource-capacity schedule
- automated overlap verifier

### 주장 C — 아직 증명되지 않음

> 실제 NPU/FPGA에서 두 attention이 동시에 실행되어 성능이 향상된다.

이를 주장하려면 다음 중 하나가 더 필요하다.

- RTL/Verilator/cycle-accurate simulator trace
- FPGA 또는 silicon performance counters
- 실제 command queue/event semantics 문서
- measured cycle/throughput comparison

## 13. 재현 명령

### 공식 clone patch 및 target 생성

```bash
git -C /home/jihwan38/act-parallel-study/upstream/act-backend apply \
  /home/jihwan38/act/experiments/act_parallel/patches/act-backend-parallel-prototype.patch

git -C /home/jihwan38/act-parallel-study/upstream/act-oracle apply \
  /home/jihwan38/act/experiments/act_parallel/patches/act-oracle-concatenate.patch

docker run --rm --entrypoint /bin/bash \
  -v /home/jihwan38/act:/workspace:rw \
  -v /home/jihwan38/act-parallel-study:/study:rw \
  -w /workspace \
  -e HOST_UID=1000 -e HOST_GID=1000 \
  -e PYTHONPATH=/study/upstream/act-backend:/study/upstream/act-oracle \
  -e ACT_PARALLEL_BUILD_DIR=/study/build \
  devanshdvj/act:v1.2-amd64 \
  -ic 'python experiments/act_parallel/QKVParallelJoin.py'
```

이미 patch가 적용된 clone에서는 `git apply` 두 줄을 다시 실행하지 않는다. 생성 스크립트는 backend와 Oracle을 만든 뒤 `resource_schedule.py`를 generated Python cost model로 자동 설치한다.

### 기능 및 schedule 검증

```bash
cd /home/jihwan38/act

docker run --rm --entrypoint /bin/bash \
  -v /home/jihwan38/act:/workspace:rw \
  -v /home/jihwan38/act-parallel-study:/study:rw \
  -w /workspace \
  -e HOST_UID=1000 -e HOST_GID=1000 \
  devanshdvj/act:v1.2-amd64 \
  -ic 'python experiments/act_parallel/test_two_gemm_join.py'

docker run --rm --entrypoint /bin/bash \
  -v /home/jihwan38/act:/workspace:rw \
  -v /home/jihwan38/act-parallel-study:/study:rw \
  -w /workspace \
  -e HOST_UID=1000 -e HOST_GID=1000 \
  devanshdvj/act:v1.2-amd64 \
  -ic 'python experiments/act_parallel/test_dual_attention_join.py'

python3 experiments/act_parallel/test_resource_schedule.py
```

### Shared-DMA schedule 확인

```bash
python3 experiments/act_parallel/resource_schedule.py \
  experiments/act_parallel/compiled_dual_attention_join.py \
  --dma shared --details
```

## 14. 최종 판단

이 연구 방향은 뜬금없는 것이 아니다. ACT가 의도적으로 추상화한 것은 tensor-level instruction의 기능과 storage/addressing이며, physical execution resource와 overlap은 빠져 있다. 바로 그 빈 부분에 NPU/특화 가속기의 병렬 resource 모델을 넣는 것은 자연스러운 후속 문제다.

가장 방어력 있는 연구 문장은 다음과 같다.

> ACT의 기존 순차 functional compilation을 보존한 채, lane-visible ISA와 conflict-serializable resource schedule을 추가하면 복수 실행 자원을 기능적으로 올바르게 사용하는 backend를 만들 수 있다. 본 실험은 dual-attention의 lane별 compilation과 functional correctness, 그리고 hazard-free overlapping schedule의 존재까지 확인했다. 다만 actual concurrency와 speedup은 hardware timing model 또는 RTL 실행으로 추가 검증해야 한다.
