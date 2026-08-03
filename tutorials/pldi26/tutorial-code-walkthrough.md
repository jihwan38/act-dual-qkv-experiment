# ACT PLDI26 Tutorial Code Walkthrough

이 문서는 현재 `/home/jihwan38/act`에 실제로 생성된 코드와 로그를 기준으로 Exercise 1–3과 QKVDual 실험의 흐름을 설명한다.

---

## 0. 전체 흐름 먼저 보기

```text
                         Exercise 1
QKV.py: TAIDL ISA specification
  ├─ D^H       : d1, d2
  ├─ Θ^H       : load/store/mov/gemm/softmax
  ├─ g_θ       : add_semantics(...)
  ├─ h_θ       : set_inputs(...), set_outputs(...)
  ├─ α, β      : add_instruction(...)
  │
  ├─ generate_oracle(qkv)
  │      └─ targets/QKV/oracle/
  │           ├─ api.py       : target-specific instruction API와 semantics
  │           └─ decorator.py : @kernel과 functional simulation runtime
  │
  └─ generate_backend(qkv)                     Exercise 3
         ├─ targets/QKV/backend/ : generated source + build
         └─ backends/QKV         : executable compiler backend


                         Exercise 2
asm/attention.py: 사람이 직접 instruction sequence와 address를 작성
       +
targets/QKV/oracle: 그 instruction sequence를 functional simulation
       +
data/{Q,K,V,attention}.dat: FPGA input/golden data
       ↓
golden과 비교


                         Exercise 3
attention.hlo: hardware-independent QKV tensor graph
       ↓ backends/QKV
asm/compiled_qkv.py: ACT가 생성한 instruction sequence와 address
       ↓ targets/QKV/oracle
golden과 비교
```

Exercise 2와 Exercise 3의 차이는 단순하다.

```text
Exercise 2: 사람이 assembly를 작성
Exercise 3: ACT backend가 HLO에서 assembly를 생성
```

Oracle과 test data는 두 경우에 동일한 검증 기반으로 사용된다.

---

# 1. Exercise 1 — QKV ISA Specification

## 1.1 Accelerator object

```python
qkv = Accelerator("QKV")
```

`Accelerator` 객체 하나가 논문의 accelerator `H`에 대응한다. 이 객체에 data model과 instruction set을 차례로 등록하면 `ISA^H = (D^H, Θ^H)`가 된다.

`"QKV"`라는 이름은 생성물의 target 이름에도 사용된다.

```text
targets/QKV/oracle/
targets/QKV/backend/
backends/QKV
```

## 1.2 Data model

```python
qkv.add_data_model("d1", [128], [64], "bf16")
qkv.add_data_model("d2", [64], [64], "bf16")
```

`add_data_model(name, access_shape, access_granularity, dtype)`로 읽으면 된다.

```text
d1 = (128, bf16[64])
d2 = ( 64, bf16[64])
```

| Buffer | Access dimension | 한 번의 access granularity | 전체 tensor 관점 |
|---|---:|---|---|
| `d1` | 128 rows | `bf16[64]` | `bf16[128,64]` |
| `d2` | 64 rows | `bf16[64]` | `bf16[64,64]` |

`d0`는 TAIDL이 암묵적으로 제공하는 byte-addressable HBM이므로 `add_data_model`을 호출하지 않는다.

## 1.3 Instruction declaration의 구조

`load_rm`을 기준으로 보면 다음 네 부분이 하나의 abstract instruction을 정의한다.

```python
instr = qkv.add_instruction(
    "load_rm",
    ["n"],                    # computational attributes α
    ["addr_in", "addr_out"], # addressing attributes β
)

instr.set_inputs(
    [["d0", ["@a.addr_in"], ["@c.n * 128"]]]
)

instr.set_outputs(
    [["d1", ["@a.addr_out"], ["@c.n"]]]
)

instr.add_semantics(...)
```

논문 용어와 코드의 대응은 다음과 같다.

| TAIDL 코드 | 논문 개념 |
|---|---|
| `add_instruction(name, comp_attrs, addr_attrs)` | abstract instruction `θ`, `α`, `β` |
| `set_inputs(...)` | input buffer와 input data slice `h_θ^(i)` |
| `set_outputs(...)` | output buffer와 output data slice `h_θ^(0)` |
| `add_semantics(...)` | abstract tensor computation `g_θ(α)` |

여기서 다음 표기법이 중요하다.

```text
@c.n        : computational attribute n
@a.addr_in  : addressing attribute addr_in
```

`set_inputs`와 `set_outputs`의 마지막 리스트는 end address가 아니라 **slice size**이다.

```python
["d1", ["@a.addr_out"], ["@c.n"]]
```

따라서 의미는 다음과 같다.

```text
start = addr_out
size  = n
slice = d1[addr_out : addr_out + n]
```

## 1.4 `load_rm` semantics

```python
instr.add_semantics("""
ENTRY load_rm {
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`, 64, 2] reshape(%In1);
    ROOT %Out0 = bf16[`@c.n`, 64] bitcast_convert(%a);
}
""")
```

이 코드는 HLO와 유사한 syntax로 `g_load_rm(n)`을 정의한다.

```text
Input  : u8[128n]
reshape: u8[n,64,2]
bitcast: bf16[n,64]
Output : bf16[n,64]
```

`reshape`는 원소의 순서와 bit를 바꾸지 않고 shape만 바꾼다. `bitcast_convert`는 두 개의 연속된 `u8` byte를 하나의 bf16 bit pattern으로 재해석한다.

예를 들어 `n=4`이면 다음과 같다.

```text
d0[addr_in : addr_in + 512]     u8[512]
        ↓ reshape
                                u8[4,64,2]
        ↓ bitcast_convert
                                bf16[4,64]
        ↓
d1[addr_out : addr_out + 4]
```

## 1.5 `load_cm`에서 transpose가 추가되는 이유

```python
%a = u8[n,64,2] reshape(%In1)
%b = bf16[n,64] bitcast_convert(%a)
ROOT %Out0 = bf16[64,n] transpose(%b), dimensions={1,0}
```

`dimensions={1,0}`은 기존 dimension 1을 새 dimension 0으로, 기존 dimension 0을 새 dimension 1로 보낸다.

```text
before: bf16[n,64]
after : bf16[64,n]
```

QKV에서 K를 `load_cm`으로 읽으면 별도의 transpose instruction 없이 scratchpad에 `K^T`가 들어간다.

## 1.6 나머지 instruction semantics

| Instruction | Buffer flow | `g_θ` |
|---|---|---|
| `load_rm` | `d0 → d1` | `bitcast(reshape(x))` |
| `load_cm` | `d0 → d1` | `transpose(bitcast(reshape(x)))` |
| `store_rm` | `d1 → d0` | `reshape(bitcast(x))` |
| `store_cm` | `d1 → d0` | `reshape(bitcast(transpose(x)))` |
| `mov` | `d2 → d1` | `copy(x)` |
| `gemm` | `d1 × d1 → d2` | `dot(x1,x2)` |
| `softmax` | `d2 → d2` in-place | `exp → reduce → broadcast → divide` |

`softmax`는 TAIDL 내부에 이름만 존재하는 primitive가 아니다. 다음 tensor operator composition으로 명시적으로 정의된다.

```text
a       = exp(x)
reduced = reduce_add(a, dimension=1)
b       = broadcast(reduced)
out     = a / b
```

## 1.7 `generate_oracle(qkv)`가 생성하는 것

```python
generate_oracle(qkv)
```

이 호출은 TAIDL specification에서 target-specific kernel programming API와 functional test oracle을 생성한다.

```text
targets/QKV/oracle/
├─ __init__.py
├─ api.py
├─ decorator.py
├─ utils.py
└─ build/
```

### `api.py`

ISA에 특화된 핵심 생성물이다.

```text
semantic_init()
  d0 : u8[hbm_size]
  d1 : bf16[128,64]
  d2 : bf16[64,64]

load_rm(n, addr_in, addr_out)
load_cm(n, addr_in, addr_out)
store_rm(...)
store_cm(...)
mov(...)
gemm(...)
softmax(...)
```

각 instruction 함수는 `fsim-compile` mode에서 다음 HLO 조각을 만든다.

```text
input buffer slice
→ QKV.py의 add_semantics에 적힌 tensor computation
→ output buffer upslice
```

즉 단순한 함수 이름만 생성되는 것이 아니라, QKV.py에 적은 data model, slice와 semantics가 실행 가능한 functional model로 변환된다.

### `decorator.py`

`@kernel`, `fsim-compile`, `fsim`을 제공하는 runtime이다.

- `fsim-compile`: kernel의 instruction sequence를 한 번 순회하며 전체 functional HLO를 만들고 JAX/XLA CPU executable로 compile
- `fsim`: input tensor를 HBM byte layout에 넣고 compiled functional model을 실행한 후 output address에서 tensor를 꺼냄

### Exercise 1에서 생성되지 않는 것

다음은 `generate_oracle`이 생성하지 않는다.

- QKV kernel의 instruction 순서
- HBM input/output address 배치
- FPGA input/golden data
- Compiler backend
- Accelerator machine code나 RTL

Exercise 1의 oracle은 **ISA의 functional simulator와 programming interface**이다.

---

# 2. Exercise 2 — Manual Kernel Programming

## 2.1 `asm/attention.py`는 무엇인가

Exercise 2에서는 사람이 다음 두 가지를 직접 작성한다.

1. HBM에 Q, K, V, output을 어디에 둘지
2. QKV를 계산하는 instruction sequence와 scratchpad address

따라서 `asm/attention.py`는 ACT compiler가 생성한 파일이 아니라 hand-written accelerator kernel이다.

## 2.2 `qkv(kernel, api)`의 두 인자

```python
def qkv(kernel, api):
```

이 함수는 test program이 두 객체를 주입하도록 작성되어 있다.

| 인자 | 실제 값 | 역할 |
|---|---|---|
| `kernel` | `targets/QKV/oracle/decorator.py`의 decorator | HBM/input/output metadata와 simulation launch를 담당 |
| `api` | generated `targets/QKV/oracle/api.py` module | `load_rm`, `gemm`, `softmax` 등 QKV instruction API 제공 |

즉 `@kernel` 형식은 사용자가 임의로 만든 문법이 아니라 TAIDL-TO oracle package가 제공하는 kernel programming model이다.

## 2.3 HBM layout

```python
@kernel(
    hbm=32768,
    input=[
        {'addr': 0,     'shape': (64,64), 'dtype': bf16}, # Q
        {'addr': 8192,  'shape': (64,64), 'dtype': bf16}, # K
        {'addr': 16384, 'shape': (64,64), 'dtype': bf16}, # V
    ],
    output=[
        {'addr': 24576, 'shape': (64,64), 'dtype': bf16}, # O
    ]
)
```

한 matrix 크기는 다음과 같다.

```text
64 × 64 × 2 bytes = 8192 bytes
```

따라서 32 KB HBM을 네 구간으로 연속 배치한다.

```text
0       ─  8191 : Q
8192    ─ 16383 : K
16384   ─ 24575 : V
24576   ─ 32767 : Output
```

`addr_in=8192`가 등장하는 이유는 K가 HBM의 두 번째 8192-byte 구간에서 시작하기 때문이다.

## 2.4 Manual QKV instruction sequence

```text
1. load_rm Q
   HBM[0] → d1[0:64]

2. load_cm K
   HBM[8192] → d1[64:128]
   load 과정에서 transpose되어 K^T가 됨

3. gemm
   d1[0:64] × d1[64:128] → d2[0:64]
   S = Q × K^T

4. softmax
   d2[0:64] → d2[0:64] in-place
   P = softmax(S)

5. mov
   d2[0:64] → d1[0:64]

6. load_rm V
   HBM[16384] → d1[64:128]
   더 이상 필요 없는 K^T 위치를 재사용

7. gemm
   d1[0:64] × d1[64:128] → d2[0:64]
   O = P × V

8. mov
   d2[0:64] → d1[0:64]

9. store_rm
   d1[0:64] → HBM[24576]
```

여기서 사용자는 data dependency뿐 아니라 storage reuse와 모든 address까지 직접 결정했다.

## 2.5 Exercise 2 test program의 정확한 흐름

Exercise 2의 원본 test는 다음을 import한다.

```python
from oracle.decorator import kernel
import oracle.api as api
from attention import qkv
```

그다음 다음 순서로 실행된다.

### Step 1 — Oracle functional model compile

```python
qkv_kernel = qkv(kernel, api)
inputs, compile_time = qkv_kernel('fsim-compile')()
```

1. `qkv(kernel, api)`가 generated decorator와 API를 hand-written kernel에 주입한다.
2. `fsim-compile` mode에서 `qkv_()`의 instruction sequence를 한 번 실행한다.
3. 이때 instruction은 실제 hardware에서 실행되는 대신 generated `api.py`가 전체 HLO functional model을 구성한다.
4. `decorator.py`가 이 HLO를 JAX/XLA CPU executable로 compile한다.

### Step 2 — Input data load

```python
Q = load_bf16_matrix("Q.dat", (64,64))
K = load_bf16_matrix("K.dat", (64,64))
V = load_bf16_matrix("V.dat", (64,64))
```

각 `.dat` 파일은 8192개의 raw byte이다. `load_bf16_matrix`는 다음과 같이 해석한다.

```text
u8[8192]
→ reshape u8[64,64,2]
→ bitcast bf16[64,64]
```

### Step 3 — Functional simulation

```python
outputs, elapsed = qkv_kernel('fsim')(Q, K, V)
```

`decorator.py`가 다음 작업을 수행한다.

1. 32768-byte HBM을 0으로 초기화
2. Q, K, V를 decorator에 선언된 address에 byte 형태로 삽입
3. Step 1에서 compile한 functional executable을 CPU에서 실행
4. HBM의 output address 24576에서 `bf16[64,64]`를 추출

### Step 4 — Independent golden comparison

```python
golden = load_bf16_matrix("attention.dat", (64,64))
max_diff = max(abs(qkv_output - golden))
```

`attention.dat`는 tutorial 실행 중 생성되는 값이 아니라 미리 준비된 FPGA QKV output이다.

현재 Exercise 2 결과:

```text
Simulation ready in 51.329 ms
Simulation ran in 11.213 ms
Max absolute difference = 0
```

이 결과가 말하는 것은 다음과 같다.

> Hand-written instruction sequence를 TAIDL-derived oracle로 실행한 결과가 제공된 FPGA golden output과 이 input case에서 정확히 일치한다.

이 테스트 하나가 ISA 전체의 수학적 soundness를 증명하는 것은 아니다.

---

# 3. Exercise 3 — Backend Generation and Automatic Compilation

## 3.1 자동화되는 부분

Exercise 2:

```text
QKV 연산을 이해
→ instruction 선택을 사람이 수행
→ scratchpad/HBM address를 사람이 배치
→ asm/attention.py 작성
```

Exercise 3:

```text
QKV 연산을 attention.hlo로 작성
→ ACT Phase 1이 instruction 선택
→ ACT Phase 2가 address 할당
→ asm/compiled_qkv.py 생성
```

사용자가 여전히 작성하는 것은 QKV의 hardware-independent tensor graph인 `attention.hlo`이다.

## 3.2 `attention.hlo`

```text
parameter Q, K, V
→ transpose K
→ dot(Q,K^T)
→ exponential
→ reduce-add
→ broadcast
→ divide
→ dot(probabilities,V)
→ output
```

이 graph에는 `load_rm`, `d1[64]`, `addr_out=24576` 같은 accelerator-specific 정보가 없다.

## 3.3 `generate_backend(qkv)`가 생성하는 것

```python
generate_backend(qkv)
```

생성 로그에 나타난 target-specific 파일:

```text
targets/QKV/backend/
├─ src/isel/rewrites/
│  ├─ ir2isa_rewrites.txt
│  └─ ir2isa_rewrites.rs
├─ src/ir/
│  ├─ buffer.rs
│  └─ egraph.rs
├─ cpp/malloc/
│  ├─ include/instructions.h
│  └─ src/
│     ├─ globals.cc
│     ├─ parser.cc
│     └─ act_malloc.cc
└─ target/release/backend

backends/QKV
```

### `ir2isa_rewrites.txt` — `g_θ`가 instruction-selection rule로 변환됨

```text
(bitcvt (reshape ?a))
    → load-rm

(dot ?a ?b)
    → gemm

(divide (exponential ...)
        (broadcast (reduce (exponential ...))))
    → softmax
```

즉 QKV.py의 semantics pattern을 HLO graph에서 발견하면 해당 ISA instruction node로 표현할 수 있게 한다.

### `buffer.rs` — data model과 instruction별 buffer binding

```text
LoadRm  : output D1, input HBM
Mov     : output D1, input D2
Gemm    : output D2, inputs D1, D1
Softmax : output D2, input D2
```

### `globals.cc` — storage capacity

```cpp
HBM : HBM_SIZE
D1  : 128 addressable rows
D2  : 64 addressable rows
```

### `instructions.h` — `h_θ`와 `e_θ`

`load_rm`에서 다음 C++가 생성되었다.

```cpp
get_h0() = [addr_out, addr_out + n]       // output
get_h1() = [addr_in, addr_in + n * 128]   // input
```

현재 QKV specification에는 별도의 instruction-specific constraint를 쓰지 않았으므로 generated `get_e()`는 빈 constraint list를 반환한다. Buffer capacity와 tensor offset 범위, def-use, overlap 조건은 generic allocator constraint에서 추가된다.

### `backends/QKV`

최종 executable compiler backend이다. `target/release/backend`를 최종 사용 위치로 복사한 파일이며 두 파일의 SHA-256도 일치한다.

## 3.4 Generated backend의 두 phase

### Phase 1 — Instruction Selection

```text
attention.hlo
→ initial e-graph
→ generated IR-to-ISA rewrites 적용
→ HLO subgraph를 QKV instruction으로 표현한 PII 후보 추출
```

실제 log에서 확인되는 항목:

```text
Starting Phase 1: Instruction Selection
E-Graph Initializer
Rewrite Applier
Graph Extractor
```

### Phase 2 — Memory Allocation and Emission

```text
PII candidate
→ topological order
→ h_θ와 storage capacity로 address constraints 구성
→ OR-Tools solver로 address 결정
→ assembly emission
```

실제 log:

```text
Topological Ordering Generator
Constraint Satisfaction Problem Generator
Google OR-Tools CP-SAT solver
Found a solution!
Code Emitter
```

## 3.5 `asm/compiled_qkv.py`에서 확인할 것

Generated assembly에는 다음이 모두 들어 있다.

1. HBM input/output metadata
2. 선택된 QKV ISA instruction sequence
3. allocator가 선택한 d1/d2 address

```python
api.load_rm(n=64, addr_in=0, addr_out=64)
api.load_cm(n=64, addr_in=8192, addr_out=0)
api.gemm(addr_1=64, addr_2=0, addr_out=0)
api.softmax(n=64, addr=0)
...
api.store_rm(n=64, addr_in=0, addr_out=24576)
```

Hand-written kernel은 Q를 `d1[0:64]`, K^T를 `d1[64:128]`에 두었다. Generated kernel은 반대로 Q를 `d1[64:128]`, K^T를 `d1[0:64]`에 둔다.

둘 다 올바르다는 사실은 **ACT가 수동 assembly를 복사한 것이 아니라 dependency와 constraint를 만족하는 다른 address allocation을 찾아냈다**는 좋은 증거이다.

## 3.6 Exercise 3 test flow

Exercise 2와 거의 같고 import 한 줄만 달라진다.

```python
# Exercise 2
from attention import qkv

# Exercise 3
from compiled_qkv import qkv
```

나머지는 동일하다.

```text
generated QKV oracle
        +
ACT-generated assembly
        ↓ fsim-compile
functional executable
        ↓ Q,K,V
output
        ↓ compare
FPGA attention.dat
```

현재 결과:

```text
Backend compile total time : 14.334342 ms
Best assembly found        : 6.99616 ms
Reported cost              : 32
Golden max difference      : 0
```

주의: 현재 generated cost model은 assembly Python 파일의 line 수를 반환한다. 따라서 cost 32를 hardware cycle이나 실제 latency로 해석하면 안 된다.

---

# 4. QKVDual Experiment

## 4.1 정확히 무엇을 수정했는가

기존 target:

```text
Shared d0
   ↕
d1 → gemm/softmax → d2
```

QKVDual target:

```text
                  Lane 0
Shared d0 ↔ d1_0 ↔ d2_0
          load/store/mov/gemm/softmax family 0

                  Lane 1
Shared d0 ↔ d1_1 ↔ d2_1
          load/store/mov/gemm/softmax family 1
```

Data model:

```text
d1,d2
→ d1_0,d2_0,d1_1,d2_1
```

Instruction set:

```text
7 instructions
→ 14 lane-specific instructions
```

두 lane의 `g_θ`는 동일하고, input/output buffer binding만 lane별로 다르다.

이 실험은 두 개의 독립 device를 대상으로 하는 distributed compilation이 아니다. **하나의 accelerator ISA description 안에 독립적인 두 storage/compute lane을 모델링한 것**이다.

## 4.2 생성된 oracle에 수정이 반영되었는가

`targets/QKVDual/oracle/api.py`에서 확인된다.

```text
Buffers:
d1_0, d2_0, d1_1, d2_1

Functions:
load_rm_0 ... softmax_0
load_rm_1 ... softmax_1
```

즉 두 lane의 functional instruction API가 모두 생성되었다.

## 4.3 생성된 backend에 수정이 반영되었는가

### Storage model

Generated `globals.cc`:

```text
D1_0[128], D2_0[64], D1_1[128], D2_1[64]
```

Generated `buffer.rs`:

```text
Gemm0 → D1_0 × D1_0 → D2_0
Gemm1 → D1_1 × D1_1 → D2_1
```

### Instruction-selection patterns

Generated `ir2isa_rewrites.txt`에는 lane 0과 lane 1의 14개 rule이 모두 존재한다.

```text
(dot ?a ?b) → gemm-0
(dot ?a ?b) → gemm-1
...
```

### Memory allocator classes

Generated `instructions.h`에는 다음 14개 class가 존재한다.

```text
LoadRm0 ... Softmax0
LoadRm1 ... Softmax1
```

### Binary identity

```text
QKV backend hash     : aa939f7d...
QKVDual backend hash : eb6b58f6...
```

QKV와 QKVDual binary가 서로 다르며, 각 `target/release/backend`와 최종 `backends/<name>`의 hash는 일치한다. 이는 수정된 source가 별도의 final backend binary로 build/copy되었다는 증거이다.

## 4.4 Same HLO를 QKVDual backend가 compile했는가

동일한 `attention.hlo`를 다음 target으로 compile했다.

```text
backends/QKVDual
→ asm/compiled_qkv_dual.py
```

Compile log:

```text
Input       : /workspace/attention.hlo
Output      : /workspace/asm/compiled_qkv_dual.py
OR-Tools    : Found a solution!
Best cost   : 32
Total time  : 15.007411 ms
```

Final assembly instruction은 모두 lane 0 family이다.

```text
load_rm_0
load_cm_0
gemm_0
softmax_0
mov_0
...
store_rm_0
```

이것은 다음 두 사실을 동시에 보여준다.

1. Compiler가 QKVDual instruction set을 실제로 사용하여 assembly를 생성했다.
2. 현재 QKV graph와 cost model에서는 두 lane을 섞지 않고 lane 0 하나만 선택했다.

## 4.5 Functional correctness

`test_qkv_dual.py`는 반드시 QKVDual oracle과 QKVDual assembly를 함께 import한다.

```python
sys.path.insert(0, "/workspace/targets/QKVDual")
import oracle.api as api
from compiled_qkv_dual import qkv
```

현재 결과:

```text
QKVDual simulation ready : 69.563 ms
QKVDual simulation run   : 15.885 ms
FPGA golden max diff     : 0
```

따라서 다음 주장은 가능하다.

> Dual-lane ISA description으로 oracle과 compiler backend가 생성되었고, 동일한 QKV HLO를 QKVDual instruction으로 compile했으며, 생성 assembly의 output이 제공된 FPGA golden과 정확히 일치했다.

다음 주장은 아직 불가능하다.

- 두 lane이 동시에 실행되었다.
- QKV workload가 두 accelerator로 partition되었다.
- 실행 시간이 빨라졌다.
- QKVDual의 모든 가능한 input에 대한 correctness가 empirical test 하나로 증명되었다.

## 4.6 Search-space 변화에서 보이는 보조 증거

동일한 extraction limit 12에서 log는 다음 차이를 보인다.

```text
Baseline e-graph nodes : 118
Dual e-graph nodes     : 158

Baseline PII candidates at limit 12 : 1
Dual PII candidates at limit 12     : 2
```

대칭적인 lane별 rewrite가 추가되어 e-graph와 후보 수가 증가한 것으로 해석할 수 있다. 단 한 번의 실행 값이므로 성능 통계로 사용하면 안 된다.

---

# 5. 무엇을 보고 “제대로 생성되었다”고 말할 것인가

성공 증거는 한 단계가 아니라 다음 다섯 단계를 모두 구분해야 한다.

## Evidence 1 — Generation completed

```text
Backend generation complete for QKVDual
Backend build complete for QKVDual
Final backend binary located at /workspace/backends/QKVDual
```

이것만으로는 target 수정이 실제 반영되었는지 충분하지 않다.

## Evidence 2 — ISA structure is reflected

다음 파일에서 두 lane을 직접 확인한다.

```text
oracle/api.py       : d1_0/d2_0/d1_1/d2_1, 14 API functions
buffer.rs           : lane별 input/output buffer assignment
globals.cc          : 네 scratchpad capacity
ir2isa_rewrites.txt : lane 0/1 semantics patterns
instructions.h      : lane 0/1 address functions와 instruction classes
```

이 단계가 “QKVDual.py를 generator가 실제로 읽었다”는 구조적 증거이다.

## Evidence 3 — A distinct usable backend exists

```text
targets/QKVDual/backend/target/release/backend
backends/QKVDual
```

두 파일 hash가 같고 baseline QKV backend hash와는 다르다.

## Evidence 4 — The backend compiled the same graph

```text
Input  : attention.hlo
Output : compiled_qkv_dual.py
Solver : Found a solution
```

Generated assembly에서 `_0` 또는 `_1` instruction을 확인한다. 이것이 수정 ISA의 instruction으로 실제 code emission이 일어났다는 증거이다.

## Evidence 5 — Generated code is functionally correct for the test

```text
QKVDual oracle
  + compiled_qkv_dual.py
  + Q/K/V input
  → output
  → FPGA golden과 max diff 0
```

이 단계가 현재 test input에 대한 end-to-end functional correctness 증거이다.

## 최종 결론에 사용하기 좋은 문장

> 단순히 generator command가 종료된 것만 확인한 것이 아니다. Generated oracle에는 두 lane의 buffer와 14개 instruction API가 존재했고, generated backend source에는 lane별 buffer assignment, rewrite, address class가 반영되었다. 이 source로 build된 별도의 QKVDual backend가 동일한 QKV HLO를 lane-0 instruction assembly로 compile했으며, 해당 assembly를 QKVDual oracle로 실행한 결과 FPGA golden과 최대 오차 0으로 일치했다. 다만 최종 assembly는 lane 0만 사용했으므로 parallel dual-lane utilization은 입증하지 못했다.

---

# 6. 발표용으로 직접 열어볼 핵심 파일

```text
ISA specification
  QKV.py
  QKVDual.py

Generated oracle
  targets/QKV/oracle/api.py
  targets/QKV/oracle/decorator.py
  targets/QKVDual/oracle/api.py

Generated backend evidence
  targets/QKV/backend/src/isel/rewrites/ir2isa_rewrites.txt
  targets/QKV/backend/src/ir/buffer.rs
  targets/QKV/backend/cpp/malloc/src/globals.cc
  targets/QKV/backend/cpp/malloc/include/instructions.h

  targets/QKVDual/backend/src/isel/rewrites/ir2isa_rewrites.txt
  targets/QKVDual/backend/src/ir/buffer.rs
  targets/QKVDual/backend/cpp/malloc/src/globals.cc
  targets/QKVDual/backend/cpp/malloc/include/instructions.h

Manual vs generated kernel
  asm/attention.py
  asm/compiled_qkv.py
  asm/compiled_qkv_dual.py

High-level input
  attention.hlo

Tests and evidence logs
  test_qkv.py
  test_qkv_dual.py
  exercise2-baseline.log
  exercise3-backend-generation.log
  exercise3-compile.log
  exercise3-test.log
  dual-backend-generation.log
  dual-compile.log
  dual-test.log
```
