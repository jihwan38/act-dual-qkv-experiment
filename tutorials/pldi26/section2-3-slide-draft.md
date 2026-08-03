# ACT Paper Reading — Background and Problem Formulation

범위: 논문 §2에서 QKV 튜토리얼 이해에 필요한 배경 + §3의 ISA 정식화  
분량: 본문 10장, 약 12–15분  
제외: tensor rewrite와 equality saturation의 상세 설명은 backend 내부를 다룰 때로 보류

---

## Slide 1. Tensor Type, Value, and Variable

### 슬라이드 본문

### Tensor

스칼라(0-D), 벡터(1-D), 행렬(2-D)을 일반화한 n-dimensional object

```text
Tensor type = E[S]

E : scalar base type ∈ {u8, i32, f32, bf16, ...}
S : shape = 각 dimension 크기의 tuple
```

예시:

```text
bf16[64,64]
= shape이 (64,64)이고 각 원소가 bf16인 tensor
```

| 용어 | 의미 |
|---|---|
| Tensor type | 원소의 base type과 shape만 지정 |
| Tensor value | 고정된 type과 각 원소의 구체적인 데이터를 가짐 |
| Tensor variable | type은 고정되어 있지만 runtime에 서로 다른 value를 담을 수 있음 |

**핵심:** Compiler는 tensor의 구조를 type으로 추론하고, runtime 데이터는 tensor variable을 통해 전달한다.

### 발표 대본

> 논문의 정식화를 이해하기 위해 먼저 tensor 관련 용어를 구분하겠습니다. Tensor type은 `E[S]` 형태로 쓰며, `E`는 원소의 scalar base type이고 `S`는 shape입니다. 예를 들어 `bf16[64,64]`는 64 곱하기 64개의 bf16 원소를 갖는 type입니다. Tensor value는 실제 원소 값까지 정해진 tensor이고, tensor variable은 type은 고정되어 있지만 runtime에 다른 value를 담을 수 있는 변수입니다. 이후 tensor operator와 accelerator instruction은 이러한 tensor variable을 읽고 새로운 tensor variable을 만듭니다.

---

## Slide 2. Abstract and Concrete Tensor Operators

### 슬라이드 본문

### Tensor operator

Tensor를 first-class object로 받아 다른 tensor를 생성하는 연산

```text
y = f_A(x1, ..., xn)

f : abstract tensor operator
A : operator attributes
f_A : attributes A가 구체화된 concrete tensor operator
```

### Example: `slice(x, s, e, p)`

```text
Abstract operator
  slice(x, s, e, p)
  - input type, start, end, stride가 parameter로 남아 있음

Concrete operator
  slice(x, s=(0,0), e=(32,64), p=(1,1))
  - compilation 중 모든 operator attribute가 결정됨
```

```text
Input  : x = bf16[64,64] tensor variable
Output : y = bf16[32,64] tensor variable
```

**Concrete라는 말은 operator attribute가 정해졌다는 뜻이며, runtime 원소 값까지 알려졌다는 뜻은 아니다.**

### 발표 대본

> Tensor compiler는 tensor operator를 사용해 tensor를 조작합니다. Operator는 type이나 shape, index 같은 operator attribute로 매개변수화됩니다. Attribute가 아직 기호로 남아 있는 상태가 abstract tensor operator이고, compilation 중 그 값들이 모두 정해지면 concrete tensor operator가 됩니다. Concrete operator는 실제 데이터 값이 아니라 tensor variable을 입력받아 tensor variable을 출력합니다. 이 abstract operator에 attribute를 대입해 concrete operator를 만든다는 구조가 뒤에서 accelerator instruction에도 동일하게 적용됩니다.

---

## Slide 3. Tensor Computation Graph — QKV Example

### 슬라이드 본문

### Tensor computation graph

```text
Node : tensor operator
Edge : operand, 즉 operator 사이의 data dependency
Form : directed acyclic graph (DAG)
```

Operator가 abstract인지 concrete인지에 따라 graph도 abstract graph와 concrete graph로 구분된다. 논문에서 별도 언급이 없으면 concrete graph를 의미한다.

### QKV computation `G_QKV`

```text
K_T    = transpose(K)
Scores = dot(Q, K_T)

Exp    = exp(Scores)
Sum    = reduce(Exp)
Probs  = div(Exp, broadcast(Sum))

Output = dot(Probs, V)
```

즉,

```text
G_QKV(Q,K,V) = softmax(Q · K^T) · V
```

여기서 사용한 `transpose`, `dot`, `exp`, `reduce`, `broadcast`, `div`는 모두 tensor operator이다.

### 사용 그림

논문 Fig. 2 — QKV tensor computation graph

### 발표 대본

> 여러 concrete tensor operator는 tensor computation graph를 구성합니다. Operator가 node이고 tensor operand와 data dependency가 edge인 DAG입니다. Running example인 QKV에서는 K를 transpose하고 Q와 dot하여 attention score를 계산합니다. 그 결과에 exp, reduce, broadcast, div를 적용하여 softmax를 만들고, 마지막으로 V와 dot합니다. 뒤에서 accelerator instruction semantics도 바로 이 tensor operator들로 작성되므로, graph와 instruction이 동일한 의미 표현 언어를 사용한다는 점이 중요합니다.

---

## Slide 4. Tensor Accelerators and Tensor-Level ISA Semantics

### 슬라이드 본문

Tensor accelerator는 systolic array, programmable dataflow, 전용 transpose/reshape unit, on-chip routing 등 서로 다른 microarchitecture를 사용한다.

그러나 compiler backend 관점에서는 다음 두 관찰이 중요하다.

### Observation 1 — ISA functionality

```text
Functional correctness를 갖는 코드를 생성하기 위해서는
microarchitecture 전체가 아니라 ISA instruction의 기능을 모델링하면 충분하다.
```

### Observation 2 — Coarse-grained instruction

```text
Tensor accelerator instruction은 scalar가 아니라
1-D, 2-D, 3-D tensor를 입력과 출력으로 다룬다.

Examples: matrix multiplication, transpose, reshape, softmax
```

### Consequence

```text
Accelerator instruction semantics
    = composition of tensor operators
```

**범위:** 이 모델은 instruction의 기능적 의미를 설명한다. 실제 cycle, 병렬성, dataflow와 같은 microarchitectural 성능까지 자동으로 설명하는 것은 아니다.

### 발표 대본

> Tensor accelerator의 내부 구현은 매우 다양하지만, 논문은 compiler backend에 필요한 두 특징에 집중합니다. 첫째, functional correctness를 위해서는 microarchitecture 전체보다 ISA instruction이 어떤 입력을 읽고 어떤 출력을 만드는지 알면 됩니다. 둘째, tensor accelerator instruction은 matrix multiplication이나 softmax처럼 tensor 단위로 동작합니다. 따라서 앞에서 정의한 tensor operator의 조합으로 instruction semantics를 표현할 수 있습니다. 이것이 tensor computation graph와 accelerator ISA를 같은 의미 체계에서 비교할 수 있게 하는 핵심 관찰입니다.

---

## Slide 5. Tensor Accelerator ISA Description

### 슬라이드 본문

Accelerator `H`의 ISA description:

```text
ISA^H = (D^H, Θ^H)
```

| 구성 요소 | 의미 |
|---|---|
| `D^H` — Data model | Programmer가 접근할 수 있는 storage unit의 집합 |
| `Θ^H` — Instruction set | Storage unit에서 data movement와 computation을 수행하는 명령어의 집합 |

### Running Example: `H_QKV`

```text
Data model D^H_QKV
  d0 : 1 MB byte-addressable global memory (HBM)
  d1 : 16 KB main scratchpad
  d2 : 8 KB intermediate buffer

Instruction set Θ^H_QKV
  Data movement : load_rm, load_cm, store_rm, store_cm, mov
  Compute       : gemm, softmax
```

```text
Tensor computation graph G_QKV
          ↓ compile
H_QKV-specific concrete instruction stream
```

### 사용 그림

논문 Fig. 3(a) — QKV accelerator 구조  
논문 Fig. 3(b) — QKV instruction semantics 요약

### 발표 대본

> 논문은 accelerator `H`의 ISA description을 data model `D^H`와 instruction set `Theta^H`의 쌍으로 정의합니다. Data model은 programmer가 접근할 수 있는 storage unit의 집합이고, instruction set은 이 storage에서 데이터를 이동하거나 계산하는 명령어들의 집합입니다. QKV accelerator에는 global memory `d0`, main scratchpad `d1`, intermediate buffer `d2`가 있습니다. Instruction set에는 다섯 개의 data-movement instruction과 `gemm`, `softmax` 두 compute instruction이 있습니다.

---

## Slide 6. Data Model `D^H`

### 슬라이드 본문

### Definition 3.1 — Tensor buffer

```text
d = (S0, E[S1])
```

| 기호 | 의미 |
|---|---|
| `S0` | Storage 위치를 선택하는 access dimensions |
| `E[S1]` | 한 번의 접근으로 읽거나 쓰는 data granularity |

QKV의 main scratchpad:

```text
d1 = (128, bf16[64])

Access dimension : 128개의 row 중 하나를 선택
Access granularity: 선택된 row에서 bf16[64]를 한 단위로 접근
전체 tensor 관점 : bf16[128,64]
```

### Definition 3.2 — Data slice

```text
d[Is:Ie]

Is : start address, inclusive
Ie : end address, exclusive
```

```text
d1[2:6] : bf16[4,64]
= d1의 2, 3, 4, 5번 row
```

주소 조건:

```text
0 ≤ Is < Ie ≤ S0
```

### Definition 3.3 — Memory state

```text
M = (d0, d1, d2, ...)
```

Memory state는 모든 tensor buffer의 현재 내용을 포함하는 tensor tuple이다.

### 발표 대본

> Data model의 storage unit은 tensor buffer로 모델링됩니다. `d=(S0,E[S1])`에서 `S0`는 접근할 위치를 선택하는 dimension이고, `E[S1]`은 한 번의 접근으로 다루는 tensor 단위입니다. QKV의 `d1=(128,bf16[64])`는 128개 row 중 하나를 주소로 고르고, 한 row를 접근하면 64개의 bf16 값을 함께 읽거나 쓴다는 뜻입니다. Instruction이 buffer 전체가 아니라 일부만 접근할 때 그 부분을 data slice라고 합니다. `d1[2:6]`은 종료 주소가 exclusive이므로 2번부터 5번까지 네 row입니다. 모든 buffer의 현재 상태를 모은 tuple이 memory state `M`입니다.

---

## Slide 7. Abstract Instruction `θ ∈ Θ^H`

### 슬라이드 본문

Abstract instruction은 instruction attribute로 매개변수화되며, data model의 tensor buffer를 읽고 수정한다.

### Two kinds of instruction attributes

```text
α : computational attributes
    computation의 tensor type, shape, 계산량을 구체화

β : addressing attributes
    input/output tensor가 놓일 buffer address를 구체화
```

### Abstract instruction semantics

```text
θ = (g_θ, {h_θ^(i)}, e_θ)
```

| 구성 요소 | 역할 |
|---|---|
| `g_θ(α)` | Input tensor에 적용할 abstract tensor computation |
| `h_θ^(0)` | Output data slice의 address |
| `h_θ^(1), ..., h_θ^(nθ)` | 각 input data slice의 address |
| `e_θ(α,β)` | Attribute와 data slice가 유효한지 나타내는 constraint |

### `load_rm`의 attribute 분류

```text
load_rm(n, addr_in, addr_out)

α = {n}
β = {addr_in, addr_out}
```

```text
g_load_rm(n)
  : u8[128n] → bf16[n,64]

h_load_rm^(1)
  : d0[addr_in : addr_in + 128n]

h_load_rm^(0)
  : d1[addr_out : addr_out + n]
```

유효성 제약의 예:

```text
1 ≤ n ≤ 128
addr_in + 128n ≤ 2^20
addr_out + n ≤ 128
```

### 발표 대본

> Instruction set은 attribute로 매개변수화된 abstract instruction의 집합입니다. Attribute는 computational attribute `alpha`와 addressing attribute `beta`로 나뉩니다. `alpha`는 계산의 tensor type과 shape, 처리량을 구체화하고, `beta`는 데이터가 실제로 놓일 주소를 구체화합니다. Abstract instruction은 `g`, `h`, `e`의 세 요소로 표현됩니다. `g_theta`는 무엇을 계산하는지, `h_theta`는 어느 data slice를 읽고 쓰는지, `e_theta`는 그 attribute 조합이 유효한지를 나타냅니다. `load_rm`에서는 row 수 `n`이 computational attribute이고, HBM과 scratchpad의 시작 주소가 addressing attribute입니다.

---

## Slide 8. Concrete Instruction and Execution

### 슬라이드 본문

### Definition 3.5 — Concrete instruction

Abstract instruction에 구체적인 `α`, `β`를 대입하고 다음 조건이 참이면 유효한 concrete instruction이 된다.

```text
e_θ(α,β) = true
```

```text
Abstract
load_rm(n, addr_in, addr_out)

Concrete
load_rm(n=4, addr_in=0, addr_out=2)
```

### Input/output data slices

```text
Input  x1 = d0[0:512] : u8[512]
Output y  = d1[2:6]   : bf16[4,64]
```

### Concrete tensor computation `f = g_load_rm(n=4)`

```text
u8[512]
   ↓ reshape
u8[4,64,2]
   ↓ bitcast_convert
bf16[4,64]
```

```text
1 row  = 64 bf16 × 2 bytes = 128 bytes
4 rows = 4 × 128 bytes     = 512 bytes
```

### Definition 3.6 — Execution

```text
E(θ_{α,β}) : M → M'

1. h_θ^(i)가 지정한 input slice들을 읽음
2. input에 g_θ(α)를 적용함
3. 결과를 h_θ^(0)가 지정한 output slice에 upslice함
4. 나머지 buffer는 기존 값을 유지함
```

```text
d0[0:512]
  → reshape → bitcast
  → d1[2:6]만 갱신
```

### 사용 그림

논문 Fig. 4 — `load_rm(n=4, addr_in=0, addr_out=2)`의 실행

### 발표 대본

> Abstract instruction에 attribute 값을 대입하고 validity constraint가 참이면 concrete instruction이 됩니다. `load_rm(4,0,2)`는 HBM의 `d0[0:512]`를 읽어 scratchpad의 `d1[2:6]`을 수정합니다. 네 row는 512바이트이고, 입력 `u8[512]`를 `u8[4,64,2]`로 reshape한 다음 두 byte를 하나의 bf16 값으로 bitcast합니다. Concrete instruction의 실행은 memory state `M`에서 `M'`으로의 deterministic transformation입니다. Input slice를 읽고 `g_theta`를 적용한 뒤 output 위치에 upslice하며, 나머지 buffer는 유지됩니다.

---

## Slide 9. When Are Graph and Assembly Equivalent?

### 슬라이드 본문

Accelerator-specific assembly:

```text
ASM_G^H
  = concrete instruction stream
  + compile-time constant tensor
```

Graph의 input/output tensor는 multi-dimensional이지만 HBM은 1-D byte-addressable memory이다.

```text
bflat(t)
  : E[S] tensor를 u8[mem(t)]로 byte-flatten
```

### Assembly side

```text
1. bflat(input X)와 bflat(const)를 HBM에 배치
2. E(θ1), E(θ2), ..., E(θN)을 순차 실행
3. Final HBM의 input/output 영역을 관찰
```

### Graph side

```text
1. Original tensor graph G에 input X를 입력
2. Golden output G(X)를 계산
3. bflat(X)와 bflat(G(X))를 연결
```

### Semantic equivalence

```text
ASM_G^H ≡^H G

모든 input X에 대해
assembly 실행 후의 HBM output과
original graph의 G(X)가 동일한 의미를 가져야 함
```

### 사용 그림

논문 Fig. 5 — Assembly execution과 graph execution의 비교

### 발표 대본

> Assembly는 concrete instruction의 순차 stream과 compile-time constant로 구성됩니다. Graph의 tensor는 다차원이지만 HBM은 byte-addressable 1차원 memory이므로, tensor를 byte tensor로 바꾸는 `bflat`을 정의합니다. Assembly 쪽에서는 input과 constant를 HBM에 넣고 instruction을 순차 실행합니다. Graph 쪽에서는 동일한 input으로 원래 graph `G`를 실행해 `G(X)`를 얻습니다. 모든 입력에 대해 assembly가 남긴 output과 `G(X)`가 동일한 의미를 가지면 assembly와 graph가 semantically equivalent합니다.

---

## Slide 10. Sound and Complete Compiler Backend

### 슬라이드 본문

Accelerator-specific compiler backend:

```text
Compiler^H(G)
    → ASM_G^H
    or FAIL
```

### Soundness

```text
Compiler^H(G) ≠ FAIL
        ⇒
Compiler^H(G) ≡^H G
```

컴파일에 성공했다면 생성된 assembly는 입력 graph와 의미적으로 동치이다.

### Completeness

```text
G와 동치인 ASM_G^H가 존재한다
        ⇒
Compiler^H(G) ≠ FAIL
```

ISA로 표현 가능한 graph라면 compiler는 대응하는 assembly를 찾아야 한다.

### Why both?

```text
항상 FAIL하는 compiler도 잘못된 assembly를 만들지 않으므로
trivially sound하다.

Completeness는 이러한 무의미한 compiler를 배제한다.
```

### Compiler backend generator의 목표

```text
CompGen(ISA^H) = Compiler^H

모든 ISA^H에 대해
생성된 Compiler^H가 sound하고 complete해야 함
```

### 튜토리얼로 넘어가는 문장

> 지금까지 tensor computation을 표현하는 언어와 accelerator ISA의 data model 및 instruction semantics, 그리고 생성된 backend가 만족해야 할 correctness를 살펴보았습니다. 이제 이 정의들이 실제 QKV ISA specification에서 어떤 코드로 나타나는지 확인하겠습니다.

### 발표 대본

> Accelerator-specific compiler backend는 tensor graph를 입력받아 assembly를 생성하거나 `FAIL`을 반환합니다. Soundness는 컴파일에 성공한 assembly가 반드시 입력 graph와 동치라는 성질입니다. Completeness는 ISA로 표현 가능한 graph가 존재할 때 compiler가 실패하지 않아야 한다는 성질입니다. 항상 `FAIL`만 반환하는 compiler도 틀린 코드를 만들지는 않으므로 trivially sound하지만, complete하지는 않습니다. 논문의 목표는 ISA description을 입력받아 이 두 성질을 만족하는 accelerator-specific compiler backend를 생성하는 것입니다.

---

## 본문에서 제외한 §2 내용

### Tensor rewrite / Foundational axioms / Equality saturation

이 개념들은 논문 전체의 ACT 알고리즘, 특히 instruction-selection phase를 설명할 때 필요하다. 그러나 다음 항목을 이해하는 선행 조건은 아니다.

- TAIDL에서 tensor type을 쓰는 방법
- Abstract instruction과 concrete instruction의 차이
- Computational/addressing attribute의 역할
- Data model과 data slice
- `g_θ`, `h_θ`, `e_θ`
- QKV ISA specification
- Oracle을 통한 concrete instruction 실행

따라서 현재 reading 본문에서는 제외하고, Exercise 3에서 generated backend의 Phase 1을 설명할 때 다음 한 문장으로 다시 도입한다.

> ACT의 Phase 1은 ISA semantics에서 생성한 rewrite를 equality saturation으로 적용하여, HLO graph와 의미가 같은 instruction-level graph를 탐색한다.
