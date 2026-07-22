# 0. Abstract
### 문제점
텐서 컴파일러는 딥러닝 워크로드의 고성능 구현을 가능하게 함. 
이러한 컴파일러는 device-specific 코드 생성을 위해 기존의 cpu, gpu 들의 코드 생성 백엔드에 의존함. 
그런데 이제 이러한 cpu, gpu가 아닌 npu라는 하드웨어가 나오게 됨. 
CPU·GPU에는 LLVM과 같은 성숙한 코드 생성 백엔드가 존재하고, TPU·Inferentia 같은 일부 상용 NPU도 자체 컴파일러 툴체인을 갖추고 있다. 반면 학계와 산업계에서 새롭게 제안되는 다수의 텐서 가속기, 특히 프로토타입 설계에는 충분한 코드 생성 기능을 갖춘 전용 백엔드가 없다.
더군다나 가속기 설계는 빠른 반복 주기를 가지고 있어서 이에 맞춰 컴파일러 백엔드를 만드는 건 쉽지 않은 일임. 
--> 따라서 애자일하게 빠르게 만들 필요가 있다. 
### 해결책
우리는 명령어 집합 아키텍처(ISA) 기술서만 주어지면 텐서 가속기용 컴파일러 백엔드를 자동으로 생성하는 컴파일러 백엔드 생성기인 **Act**를 소개한다. 
먼저 텐서 가속기 ISA를 기술하기 위한 새로운 명세를 도입하여 컴파일러 백엔드 생성 문제를 공식적으로 정의한다.
다음으로, 텐서 가속기에서 흔히 볼 수 있는 사용자 프로그래밍 가능 메모리와 복잡한 매개변수화된 명령어를 지원하도록 ACT를 설계한다. 
- 새로운 매개변수화된 **동치성 포화(equality saturation)** 기반의 명령어 선택 단계
- **제약 조건 프로그래밍(constraint programming)** 기반의 메모리 할당 단계
### 결과
산업계와 학계의 세 가지 가속기 플랫폼에 대한 컴파일러 백엔드를 생성하고, 낮은 컴파일 오버헤드를 유지하면서도 수작업으로 최적화된 커널 라이브러리를 사용하여 작성된 코드와 대등하거나 이를 능가하는 성능을 보여줌. 

---
# 1. Introduction
###  텐서 컴파일러의 역할과 계층적 파이프라인
* ML 실무자들은 TensorFlow, PyTorch 등의 언어를 사용하며, XLA, TorchInductor, TVM 같은 컴파일러를 통해 이를 고성능 실행 파일로 낮춤(Lowering) 
  --> 최종 사용자의 생산성과 딥러닝 모델의 고성능 구현을 모두 가능하게 함. 
* **계층적 컴파일 파이프라인 (Hierarchical Compilation Pipeline)**[Figure. 1]:
	  1. 텐서 프로그래밍 언어로 작성된 텐서 프로그램 -> 텐서 연산자 기반 IR (텐서 연산 그래프)로 변환.
	  2. 그래프 수준 최적화 적용 (그래프 수준 최적화를 거친 전체 텐서 연산 그래프는 수천 개의 노드 규모에 이를 수 있음).
	  3.  최적화된 그래프를 10~50개 노드 크기의 하위 그래프(텐서 커널)로 분할.
	  4. 기존 컴파일러 백엔드를 통해 개별적 및 병렬적으로 기계어 컴파일 수행.
	![](Pasted%20image%2020260704181111.png)
* XLA 컴파일러 사례: MLIR 프레임워크를 사용하여 고수준 연산자(HLO)를 저수준 LLVM IR로 점진적으로 변환 후, LLVM 백엔드(x86, NVPTX 등)를 통해 기계어 생성. 
---
## 1.1 Need for Generation of Accelerator-specific Compiler Backends
###  NPU의 등장
* 텐서 연산의 성능을 극대화하기 위해 도메인 특화 텐서 가속기(NPU)가 다수 제안됨.
* **상용 가속기**: Google TPU, Amazon Inferentia & Trainium, Xilinx Versal AI Core, Intel AMX.
* **학계 설계**: Gemmini, FEATHER, Eyeriss.
* 각 가속기들은 프로그래밍 가능한 메모리 계층 구조와 연산 기능이 모두 달라 하드웨어 다양성이 매우 높음.
* 새로운 하드웨어 아키텍처가 성공적으로 확산되려면 장치 전용 코드를 뽑아주는 **성숙한 컴파일러 백엔드**가 필수적임
  * *예시:* CPU/GPU 컴파일 파이프라인은 주로 LLVM 백엔드에 의존함.
  * *예시:* Google(TPU)과 Amazon(Inferentia)은 대중화를 위해 자체 컴파일러 툴체인에 막대한 예산을 투자함 (TPUv3 백엔드는 수백 개의 Fused Kernel을 지원). 
###  현 NPU 연구의 한계점
* 학계 등 문헌(Literature)에 제안된 대다수의 텐서 가속기는 제대로 된 컴파일러 백엔드가 없음.
* 조사에 따르면 신규 가속기 논문의 대다수가 단일 연산자 수준(Operator-level, 예: Conv)이나 합성 커널(Synthetic Kernel) 위주로만 단편적인 평가를 수행함.
* 그 한 원인으로, 다양한 tensor computation graph에 대해 device-specific code를 생성할 전용 백엔드가 부족하다는 점을 들 수 있다. 수작업 kernel library는 미리 구현된 kernel 집합만 지원하므로, 그 경계를 넘어서는 fusion 기회를 놓칠 수 있다.
* **결론:** 임의의 융합된 텐서 커널(Arbitrary Fused Tensor Kernels)까지 유연하게 기계어로 생성해 줄 컴파일러 백엔드가 가속기 활성화를 위해 반드시 필요함.
	* 가속기 아키텍처 연구는 주기가 매우 빠르고 다양하게 변함.
	* 칩 설계가 바뀔 때마다 CPU/GPU처럼 백엔드를 사람이 손으로 새로 짜는 방식은 너무 번거롭고 속도를 따라갈 수 없음.
	* **따라서 가속기 명세(ISA Descriptions)로부터 컴파일러 백엔드를 자동으로 빌드하는 체계적인 자동화 접근법(Systemic Approach)이 시급함 (ACT의 개발 동기)**.
---
## 1.2 Challenges & Goals
### 기존 연구의 한계 (Prior Works)
* **Vegen, Isaria, Diospyros:** ISA 시맨틱 기반의 자동 벡터라이저 생성에는 성공했으나, **고정 크기(Fixed-size)** 벡터 명령어만 처리 가능.
* **3LA:** ILA 프레임워크 기반 가속기 컴파일러 지원을 개척했으나, **스크래치패드 재사용을 모델링하지 못해** 호스트 메모리 I/O 오버헤드가 큼.
	* NPU 하드웨어가 지원하는 연산 패턴(예: `MatMul -> Add -> ReLU`)을 템플릿으로 가지고 있다가, 인공지능 모델 그래프에서 이와 유사한 구조를 가진 부분을 유연하게 패턴 매칭(Graph Pattern Matching)하여 "이 부분은 가속기로 던지자!"라고 결정하게 함. 
	* 그래프에서 NPU로 던질 커널들을 찾아내는 매칭은 잘했음. 하지만, 조각과 조각 사이에서 데이터가 NPU 내부 메모리(스크래치패드)에 그대로 남아있어도 된다는 점(데이터 재사용)을 계산하지 못함. 
	* 따라서 굳이 호스트 CPU 메모리(DRAM)로 무겁게 내보냈다가, 두 번째 조각을 할 때 다시 NPU로 무겁게 들고 들어오는 비효율(Expensive Reads/Writes)이 발생.
* **Exo:** 스크래치패드 자체는 모델링했으나, **메모리 관리를 사용자(사람)에게 전가**함.
> [!NOTE] Vectorizer가 뭐지..? 
> 현대의 CPU와 GPU 안에는 덧셈 명령어 하나를 내렸을 때, 여러 개의 숫자를 한 방에 더할 수 있는 특수한 하드웨어 장치와 거대한 레지스터(예: 인텔의 AVX, ARM의 NEON)가 들어있습니다. 이를 **SIMD**라고 부름.
> 컴파일러 내부의 **벡터라이저**는 프로그램에 있는 반복문(Loop)을 감지해서, 이 SIMD 기능을 쓰도록 코드를 리모델링하는 역할을 함. 
> ```c
> // 벡터화 전 (Scalar 코드) 
  for (int i = 0; i < 8; i++)
  { C[i] = A[i] + B[i]; }
> ```
> ```c
// 벡터라이저가 하드웨어 전용 기계어로 자동 변환한 후 (Vector 코드 예시)
// 8개의 정수(32비트 * 8 = 256비트)를 AVX 레지스터에 통째로 싣고 한 번에 더함
__m256i a_vec = _mm256_loadu_si256((__m256i*)A);
__m256i b_vec = _mm256_loadu_si256((__m256i*)B);
__m256i c_vec = _mm256_add_epi32(a_vec, b_vec); // 덧셈 1번 실행
_mm256_storeu_si256((__m256i*)C, c_vec);
> ```
### Challenges
Challenge 1: 사용자 프로그래밍 가능 스크래치패드 관리
* **상황:** NPU는 명시적으로 제어해야 하는 온칩 스크래치패드 메모리 계층을 가짐.
- **복잡성:** **다차원 어드레싱:** Banked 메모리 구조 등으로 인해 주소 지정이 복잡함 (예: TPUv3).
	- **다차원 기본 데이터 요소:** 하드웨어가 다루는 기본 단위가 큼 (예: TPUv1의 256-벡터, Intel AMX의 16x64 행렬 타일).
* **요구사항:** 컴파일러 백엔드가 연산 중 데이터의 할당 및 버퍼 재사용을 **사람 개입 없이 자동으로 관리**해야 함.
> [!NOTE] 다차원 어드레싱...? 
> 텐서 가속기의 사용자 제어 저장공간은 단순한 1차원 byte 배열이 아니라, 여러 개의 row, tile, bank 또는 연산 유닛별 저장영역처럼 ISA 관점에서 여러 차원의 좌표를 가질 수 있다.
>
>ACT는 이러한 저장공간을 실제 회로나 배선 수준에서 분석하지 않고, 여러 access dimension을 가진 tensor buffer로 추상화한다. 명령어가 읽고 쓰는 영역은 tensor buffer의 data slice로 표현한다.
>
예를 들어 `d1=(128, bf16[64])`이면 `d1`은 128개의 주소 지정 가능한 row를 가지며, 각 row의 접근 단위는 64개의 bf16 값이다. `d1[2:6]`은 그중 네 개 row에 해당한다.
>
Bank 구조나 여러 연산 유닛 때문에 ISA 주소가 다차원적일 수 있지만, ACT가 마이크로아키텍처 수준의 bank conflict나 데이터 라우팅을 직접 최적화하는 것은 아니다.


Challenge 2: 복잡하고 매개변수화된(Parameterized) ISA 명령어
* **상황:** 텐서 가속기 명령어는 행렬 모양이나 루프 횟수를 제어하는 가변 매개변수를 포함함. 쉽게 말해, 명령어가 수행하는 기본 연산은 같지만, 명령어에 주어지는 shape나 실행 횟수 관련 매개변수에 따라 한 번의 명령어가 처리하는 데이터 크기와 반복 범위가 달라질 수 있음.
  * *예시 (TPUv1):* Matrix Multiply 연산 시 입력 크기가 $B \times 256$으로 주어지며, 여기서 $B$는 명령어 매개변수임. 이를 $256 \times 256$ 크기의 상수 가중치 입력과 곱하여 $B \times 256$ 출력을 생성. 
* **요구사항:** 기존의 고정 크기 벡터라이저 모델로는 대응 불가. 가속기 전용 백엔드 생성기는 여러 가속기에 공통으로 적용할 수 있는 일반적인 방식으로 이러한 매개변수화된 ISA 명령어를 표현하고 처리할 수 있어야 함.
### Goals
* Goal 1: 높은 컴파일 커버리지 (Increased Coverage)
	-  텐서 가속기는 종종 튜링 완전하지 않기 때문에, 일부 연산자나 텐서 커널은 host에서 처리하는 fallback이 필요함.
	- 호스트 폴백이 많아지면 성능 갉아먹음 $\rightarrow$ 가능한 한 host fallback을 줄이기 위해, 가속기가 지원할 수 있는 텐서 커널에 대해 높은 컴파일 커버리지를 확보해야 함. 논문은 이를 위해 sound하고 complete한 백엔드를 생성하는 것을 목표로 하며, 두 개념의 정확한 정의는 §3에서 제시함.
* Goal 2: 완전 자동화 (Full Automation)
	- 백엔드 개발에 필요한 엔지니어링 노력을 최소화하기 위해, ISA description만을 입력으로 받아 백엔드 생성 과정을 자동화하는 것을 목표로 함.
---
## 1.3 Our Solution 
###  Core Insight
- **직관적 해석:** 기존에는 Tensor IR과 ISA semantics의 표현 체계가 달라 자동 변환 규칙을 만들기 어려웠다고 볼 수 있음.
* **해결책:** Tensor IR에서 사용하는 동일한 operator language를 가속기 ISA description의 일부, 특히 명령어의 계산과 scratchpad access를 표현하는 데 활용함.
* **이점:** 
	1. 복잡한 온칩 메모리 접근을 **'텐서 슬라이싱(Slicing)'** 연산으로 명쾌하게 모델링 (Challenge 1 해결).
	2. 하드웨어 명령어에 가변 매개변수 정보를 풍부하게 내장 가능 (Challenge 2 해결).

> [!NOTE] 텐서 슬라이싱...?
>-  **기존 문제 (복잡한 온칩 메모리 접근):**Scratchpad의 접근 구조가 다차원적이고 접근 단위도 다양하므로, 명령어가 어떤 영역을 읽고 쓰는지를 일반적인 방식으로 표현하기 어려움.
>- **ACT의 텐서 슬라이싱 모델링:**  Scratchpad의 접근 영역을 tensor와 그 sub-tensor에 대한 slicing 연산으로 표현함.
> * **작동 원리:** ISA 명령어가 scratchpad의 어떤 부분을 읽거나 쓰는지를 tensor slicing 형태로 모델링함.
> * **이점:** 이를 통해 서로 다른 가속기의 복잡한 메모리 접근을 Tensor IR과 호환되는 공통된 표현 방식으로 다룰 수 있음. 
> * 이러한 표현은 이후 constraint programming 기반 메모리 할당을 구성하기 위한 기반이 됨.

---

Act는 컴파일러 백엔드의 각 단계를 ISA 기술서에 의해 매개변수화함으로써 자동 생성을 달성하며, 각 가속기의 ISA 기술서가 주어지면 해당 가속기에 맞게 구체화됨. Act가 생성한 백엔드는 텐서 커널(즉, 텐서 연산 하위 그래프)을 입력으로 받아 가속기 전용 어셈블리 코드를 생성. 
이게 무슨 말이냐..? 
* 기존 방식 (하드코딩): 특정 하드웨어의 스펙(메모리 크기, 명령어 종류)을 컴파일러 소스코드에 직접 고정하여 작성 $\rightarrow$ 칩이 바뀌면 컴파일러를 새로 짜야 함.
* ACT 방식 (매개변수화): 컴파일러 백엔드의 핵심 단계들을 칩에 상관없이 작동하는 '범용 엔진(틀)'으로 설계하고, 하드웨어의 세부 스펙은 외부에서 주입받는 '매개변수(변수)'로 처리.
* **자동 생성의 원리:** 사용자가 가속기의 ISA description을 제공하면, ISA에 독립적인 범용 backend framework가 이를 매개변수로 받아 해당 ISA에 특화된 backend로 구체화됨. 따라서 가속기마다 backend 로직을 처음부터 직접 구현할 필요가 없음.
---
Act 생성 백엔드는 두 가지 주요 단계로 구성됨. 
### Phase 1: 명령어 선택 (Instruction Selection)
* Equality saturation을 이용해 입력 tensor graph의 여러 의미적으로 동등한 표현을 e-graph에 누적하여 탐색함. 
* ISA description으로부터 IR-to-IR 및 IR-to-ISA rewrite를 생성하여 사용함. 
* 가변 크기 속성을 가진 parameterized instruction을 처리하기 위해 partially instantiated instruction(PII)이라는 중간 표현을 도입함. 
* PII의 구체적인 구조와 어떤 속성이 먼저 결정되는지는 이후 절에서 설명됨.
### Phase 2: 메모리 할당 (Memory Allocation)
* Constraint programming을 기반으로 memory allocation을 수행함. 
* 텐서 가속기의 복잡한 multi-dimensional buffer access를 처리할 수 있도록 설계됨. 
* 구체적인 제약식과 주소 할당 방식은 이후 절에서 설명됨.
### 보장 장치: 이중 폴백 (Intra/Inter-phase Fallback)
* Act는 각 phase 내부와 phase 사이에 fallback path를 둠. 
* 이 fallback path는 생성된 backend의 completeness를 보장하기 위한 장치임. 
* 구체적인 실패 조건과 fallback 동작은 이후 절에서 설명됨.
---
###  성과
* **[§3] 이론적 포멀리즘 정립:** 가속기 ISA 명세를 수학적으로 기술하는 새로운 tensor accelerator ISA formalization 제시 및 백엔드의 정당성(Soundness)/완전성(Completeness) 기준 정의. 
* **[§4-§7] 완전 자동화 프레임워크 구현:** 사용자가 ISA description을 제공하면, 별도의 ISA-specific backend logic을 직접 구현하지 않고 해당 ISA에 특화된 compiler backend를 자동 생성하는 방법론을 제시함.
* **[§8] 비용 모델:** 비용 모델을 활용하여 performant code를 생성하는 ACT 기반 code generator를 설계함.
* **[§9.2] 3대 플랫폼 범용성 검증:** 산업계 상용 칩(**Intel AMX**), 학계 오픈소스(**Gemmini**), **ADL 기반 가속기** 등 아키텍처가 상이한 3가지 플랫폼 백엔드 생성 성공. 
* **[§9.3, §9.4] 성능 및 효율성 입증:** 
	* 연산 성능: 최첨단(SOTA) 수작업 최적화 커널 라이브러리 코드 대비 **최대 1.77배 속도 향상** 달성. 
	* **컴파일 시간:** 매우 큰 kernel에서도 backend compilation time이 1초 미만이었으며, 390-node kernel에서 311ms를 기록함.
---
# 2 BACKGROUND
## 2.1 텐서 컴파일러의 텐서 및 연산 표현
### 텐서의 개념적 정의
텐서는 스칼라(0차원), 벡터(1차원), 행렬(2차원) 개념을 차원으로 일반화하여 표현한 다차원 배열 구조임. 기본 스펙은 E[S] 형태로 기술됨. 
- $E[S]$를 가진 텐서는 스칼라 기본 유형 $E \in \mathbf{E}$의 요소들로 구성된 형상(shape) $S$를 가짐. 
- 형상 $S$는 각 차원의 크기를 나타내는 정수들의 튜플로 표현됨. 
- $\mathbf{E}$는 uint8 (u8), int32 (i32), float32 (f32), bfloat16 (bf16)과 같은 기본 유형들의 집합임. 
**Tensor value:** 고정된 tensor type을 가지며, 각 element에 들어 있는 구체적인 데이터가 정해져 있는 하나의 tensor 값.  
**Tensor variable:** 고정된 tensor type을 가지지만, runtime에 서로 다른 tensor value를 담을 수 있는 변수.
### 텐서 연산자
XLA나 TorchInductor 같은 텐서 컴파일러는 텐서 연산자를 사용하여 텐서를 일급 객체로 다룸. 이러한 연산자들은 대개 텐서 유형에 무관하며(agnostic), 다양한 연산자 매개변수들에 의해 매개변수화됨. 이러한 매개변수들을 연산자 속성(operator attributes)이라고 부름. 

ex) XLA의 $\text{slice}(x,s,e,p)$ 연산자: 어떠한 텐서 유형이든 입력 텐서 $x$로부터 지정된 인덱스 $s$에서 시작하여 인덱스 $e$에서 끝나고, 스트라이드(stride)가 $p$인 하위 텐서를 추출. 
--> 여기서 $x$의 텐서 유형과, $s, e, p$는 $\text{slice}$의 연산자 속성임. 이러한 속성들로 매개변수화된 텐서 연산자를 추상 텐서 연산자라고 부름. 
--> 이러한 연산자 속성들은 주어진 모델을 컴파일하는 동안 인스턴스화되며, 이렇게 인스턴스화된 텐서 연산자를 구체 텐서 연산자(concrete tensor operator)라고 부르며, 이는 텐서 변수를 입력으로 받아 텐서 변수를 출력으로 내보냄. 
**추상 텐서 연산자**: tensor type, shape, index 등 operator attribute가 아직 구체적인 값으로 완전히 인스턴스화되지 않은 기호화된 매개변수 형태로만 정의된 유연한 상태의 연산자. (예: 위에서 본 것과 같은 가변 범위를 추출하는 추상 slice 연산자)
**구체 텐서 연산자**: 모든 operator attribute가 구체화되어 tensor variable을 입력받고 완전히 인스턴스화된 연산자임. 입력 텐서 변수들을 토대로 연산을 수행하여 최종 출력 텐서 변수를 방출함.

속성 $A$로 인스턴스화되어 구체 텐서 연산자 $f_A$를 생성하는 추상 텐서 연산자 $f$를 가정해 봄. 
이 연산자는 $n$개의 텐서 변수 $X = (x_i |^n_{i=1})$를 입력으로 받아 출력으로 텐서 변수 $y$를 계산. 
 $y = f_A(x_1, \dots, x_n)$ 또는 줄여서 $f_A(X)$로 표현됨. 
[XLA HLO 기반 주요 텐서 연산자 목록 명세 테이블 (Table 1)] 
![](Pasted%20image%2020260711195951.png)
### 텐서 연산 그래프 구조
텐서 컴파일러는 내부적으로 연산들(입력된 딥러닝 연산 구조)을 텐서 연산 그래프로 표현. 
텐서 연산 그래프는 텐서 연산자를 노드(node)로, 피연산자를 에지(edge)로 갖는 방향성 비순환 그래프(DAG). 
내부 연산자들의 구체화 여부에 따라 abstract graph와 concrete graph로 구분하며, 별도 명시가 없으면 이 논문에서 tensor computation graph는 concrete graph를 의미함.
[Transformer 아키텍처의 Attention 연산 그래프 시각화 (Fig. 2)] 
![296](Pasted%20image%2020260711220921.png)
### 그래프 리라이트와 시맨틱 동치성
**텐서 리라이트(Tensor Rewrites)**: 텐서 리라이트 $P_l \rightarrow P_r$은 연산자 속성에 대한 특정 전제 조건 하에 텐서 연산 하위 그래프 $P_l$을 다른 하위 그래프 $P_r$로 대체하는 시맨틱 보존(semantic-preserving) 규칙
- 즉, Operator attribute에 관한 특정 precondition 아래에서 한 tensor computation subgraph를 의미적으로 동일한 다른 subgraph로 치환하는 규칙임.

**기초 공리 집합 (Foundational Axioms) (R)**: 컴파일러 내부 IR의 변환 정당성을 지탱하는 근본 공리계를 뜻함. XLA 컴파일러 시스템이 보유한 175개 이상의 규칙 중 수학적 정당성 검증을 통과한 115개의 규칙(TensorRight [8]에 의해 완전한 일반성까지 검증되었음)을 표준 공리계 R로 채택하여 활용함. 
(예: 중첩된 slice 연산 수식을 단일 slice 수식으로 병합하는 규칙 $\text{slice}[s_1:e_1] (\text{slice}[s_2:e_2](x)) \rightarrow \text{slice}[s_1+s_2:e_1+s_2](x)$)

**시맨틱 동치(Semantic Equivalence) (≡R)**: 두 텐서 연산 그래프 $G_1$과 $G_2$가 $\mathcal{R}$에 포함된 리라이트 규칙들을 적용하여 서로 변환될 수 있다면, 이 두 그래프는 시맨틱 동치라고 하며 $G_1 \equiv_{\mathcal{R}} G_2$로 표기

---
## 2.2 Tensor Accelerators
### NPU 특징 및 다양성
텐서 가속기(일명 신경망 처리 장치, NPU)는 시스톨릭 어레이(systolic array) 기반 실행과 같은 다양한 마이크로아키텍처적 혁신을 사용하여 텐서 연산에 최적화된 하드웨어 가속기 클래스. 
어떤 가속기들은 프로그래밍 가능한 데이터 흐름(dataflows)을 지니고 있는 반면, 다른 것들은 고정되어 있음. 이들은 지능형 온칩 라우팅(on-chip routing)과 같은 새로운 혁신과 함께 행렬 전치(transpositions), 행렬 형상 변경(reshaping) 유닛 등과 같은 다양한 기능 유닛을 가지고 있음. 
### 컴파일러 백엔드 관점의 2대 핵심 착안점
가속기 구조는 다양하지만 본 논문은 컴파일러 자동 생성을 위해 다음 두 가지 특징에 주목함.
1. 컴파일러 백엔드의 관점에서 정당한(sound) 코드를 생성하기 위해서는 마이크로아키텍처 구현을 명시적으로 모델링하지 않고 ISA의 기능에만 집중하는 것으로 충분함. 
2. 이러한 가속기 대부분은 1차원, 2차원 또는 3차원 텐서를 입력으로 받아 작동하는 **큰 연산 단위의 coarse-grained instruction**을 지원함(예: 행렬 곱셈 명령어). 따라서 CPU와 같은 더 범용적인 ISA에 비해 더 높은 수준(higher level)에서 ISA 시맨틱을 모델링할 수 있음. 
---
## 2.3 Term Rewriting using Equality Saturation
전통적인 용어 리라이트(term rewriting) 방식은 파괴적(destructive)이어서, 리라이트가 적용되는 순서에 최적화가 민감하게 반응함. 이를 패스 적용 순서 문제(phase-ordering problem)라고 함. 
### 동치성 포화와 e-graph의 대안 제시
Equality saturation은 phase-ordering problem을 극복하기 위해 기존 표현을 제거하지 않고, rewrite로 생성된 여러 동치 표현을 e-graph에 함께 누적함. E-graph는 용어들 간의 동치 관계를 조밀하게 표현할 수 있음.
e-graph는 동일한 수학적 의미를 지닌 노드 묶음인 동치 클래스(e-classes)와 그 내부의 개별 표현식인 동치 노드(e-nodes) 구조를 통해 방대한 동치 관계를 효율적으로 압축 관리함. 아무튼 E-graph는 동치 클래스(e-classes)들의 집합이며, 각 동치 클래스는 동치 노드(e-nodes)들의 집합.
* e-class (동치 클래스): 연산 결과의 수학적 의미가 동일한 표현식들을 한곳에 묶어두는 하나의 그룹(방) 개념임. 
* e-node (동치 노드): 해당 e-class 그룹 내부에서 공존하는 구체적인 개별 연산자 표현식들(카드로 비유)을 의미함. 
* 압축의 원리: 상위 연산 그래프에서 해당 결과값이 필요할 때 개별 노드가 아닌 e-class 방 자체를 포인터로 가리키도록 연결함. 이 연결 하나만으로 방 내부의 모든 연산 대안(e-nodes)이 자동으로 동시 공유되므로, 방대한 경우의 수를 공간 낭비 없이 극도로 조밀하게 표현할 수 있음.
> [!NOTE] 무슨 말이지...?
>1. e-class (동치 클래스) = "같은 결과를 내는 방"
> 	- ACT 컴파일러는 메모리에 연산 결과가 $2x$가 되는 방을 딱 하나만 만듬. 이 방의 이름이 바로 `e-class`. 이 방은 '어떤 연산을 하든 최종 결과가 똑같은 놈들의 그룹'을 뜻함.
> 2. e-node (동치 노드) = "방 안에 들어있는 구체적인 연산 방법"
> 이 $2x$ 방 안에다가 가능한 연산 방법들을 카드처럼 집어넣음.
> 	- 1번 카드: `* (x, 2)` 
> 	- 2번 카드: `+ (x, x)`
> 	- 3번 카드: `<< (x, 1)`
>	 -  이 카드 하나하나가 바로 `e-node`. 즉, 하나의 방(e-class) 안에 여러 개의 연산 카드(e-node)들이 함께 살고 있는 구조.
### 동치성 포화의 3단계 워크플로우
- 초기화: 입력된 텐서 연산식 그래프를 기반으로 최초의 e-graph 구조를 빌드함.
- 탐색: 준비된 리라이트 규칙들을 더 이상 새로운 표현이 추가되지 않는 포화 상태나 지정된 타임아웃에 도달할 때까지 전방위로 적용하여 그래프를 확장함.
- 추출: 최종 e-graph에서 최적의 term을 추출함.
---
# 3. Problem Formulation
## 컴파일러 백엔드 생성 문제의 정식화
이 절에서는 가속기 ISA description만으로 sound하고 complete한 compiler backend를 생성하는 문제를 정식화 함. 
전체 구성은 다음과 같음. 
1. 기존 텐서 및 텐서 연산자 형식 모델을 기반으로 텐서 가속기 ISA description을 정식화함 (§3.1~§3.3). 
2. Tensor computation graph와 accelerator-specific assembly code 사이의 semantic equivalence를 정의함 (§3.4). 
3. 이 동치 관계를 이용해 compiler backend의 soundness와 completeness를 정의함 (§3.5).
## ISA 시맨틱 모델링의 핵심 관찰 
Tensor accelerator는 다차원 tensor 데이터를 처리하는 coarse-grained instruction을 지원함. 따라서 ACT는 Table 1의 tensor operator 조합을 사용하여 accelerator instruction set의 semantics를 표현함. 저자들이 아는 한, 이는 tensor accelerator ISA description에 대한 최초의 형식화임. 
## Running Example: 가상 QKV 가속기 $H_{QKV}$
Figure 3은 이후 설명에 사용되는 가상의 QKV accelerator를 제시함.
![[Pasted image 20260721064127.png]]
Figure 3(a)는 가상의 QKV 가속기 $H_{QKV}$의 상위 수준 구조를 나타냄. Figure 3(b)는 해당 가속기의 명령어 집합 $\Theta^{H_{QKV}}$에 포함된 명령어들의 연산 의미를 나타냄. 그림의 Tensor variable의 색상은 데이터가 저장되는 storage unit $d_0$, $d_1$, $d_2$를 구분함.

---
## 3.1 Tensor Accelerator ISA Description $\mathrm{ISA}^{H}$

Tensor accelerator의 ISA description은 다음 두 요소로 구성됨.

1. Scratchpad와 같은 사용자 프로그래밍 가능 저장장치들의 집합인 **data model**
2. 저장장치에서 데이터 이동 및 연산을 수행하는 **instruction set**

이는 x86 ISA가 register와 memory로 구성된 data model과 `add`, `sub`, `mov` 등의 instruction set으로 구성되는 것과 유사함.

저장장치에는 input, output, intermediate variable이 저장됨.

Tensor accelerator의 저장장치는 intermediate tensor data를 저장하며, 흔히 multi-dimensional shape을 가짐.
### Running Example: $H_{QKV}$

Fig. 3(a)의 가상 QKV accelerator $H_{QKV}$는 Fig. 2의 QKV kernel $G_{QKV}$를 지원함.
#### Storage Units
- 16KB scratchpad
- 8KB intermediate buffer
- DMA engine을 통해 접근하는 global memory
#### Compute Units
- General matrix multiplication(`gemm`) unit
- Softmax activation unit
#### Instruction Set
- 5개의 data movement instruction
- 2개의 compute instruction

`gemm` unit은 다음과 같은 구조로 구현될 수 있음.
- Gemmini와 같은 output-stationary 또는 weight-stationary 2-D systolic array
- MAERI 또는 FEATHER와 같은 더 복잡한 accelerator design

이후 논문 전체에서 $H_{QKV}$를 running example로 사용함.

---
## 3.2 Data Model $D^{H}$

Scratchpad와 같은 사용자 프로그래밍 가능 저장장치는 추상적으로 **tensor buffer**로 표현됨.

Tensor buffer의 차원은 다음 두 부분으로 구분됨.

- **Access dimensions:** 저장장치에서 접근할 위치를 선택하는 차원
- **Granularity of data access:** 한 번의 접근으로 읽거나 쓰는 데이터의 단위

Accelerator instruction이 tensor buffer의 일부를 읽거나 수정할 때 해당 부분 텐서를 **data slice**라고 함.

Host processor가 접근할 수 있는 byte-addressable 1-D global memory인 HBM이 존재한다고 가정하며, 이를 $d_0$로 나타냄.

### Definition 3.1: Tensor Buffer

타입이

$$
(S_0,E[S_1])
$$

인 tensor buffer $d$는 shape $S_0$의 다차원 저장장치이며, 각 위치에 동일한 tensor type $E[S_1]$의 데이터를 저장함.

- $S_0$: access dimensions
- $E[S_1]$: data access granularity

따라서 tensor buffer $d$는 다음 tensor type으로도 볼 수 있음.

$$
E[S_0,S_1]
$$

이때 앞의 $\dim(S_0)$개 차원이 access dimension으로 사용됨.

즉, $S_0$로 특정 저장 위치를 선택하면 해당 위치에서 $E[S_1]$ 단위의 데이터를 접근함.

### Definition 3.2: Data Slice

Tensor buffer $d$의 data slice는 다음과 같이 표현됨.

$$
d[I_s:I_e]
$$

해당 data slice의 tensor type은 다음과 같음.

$$
E[(I_e-I_s),S_1]
$$

주소는 다음 조건을 만족함.

$$
I_s,I_e\in\mathbb{N}_0^{|S_0|}
$$

$$
I_s<I_e\leq S_0
$$

- $I_s$: 시작 주소이며 포함됨
- $I_e$: 종료 주소이며 포함되지 않음
- 주소 체계는 zero-based multi-dimensional addressing임

### Definition 3.3: Memory State

Memory state $M$은 각 tensor buffer의 현재 상태를 포함하는 tensor tuple임.

$$
M=(d_0,d_1,\ldots)
$$

### $H_{QKV}$의 Scratchpad 표현

16KB scratchpad $d_1$은 128개의 row로 구성되며, 각 row는 길이가 64인 `bf16` vector를 저장함.

명령어는 scratchpad를 row granularity로 읽거나 수정함.

따라서 $d_1$은 다음과 같이 표현됨.

$$
d_1=(128,\mathrm{bf16}[64])
$$

여기서
- $128$: 접근 가능한 row의 개수
- $\mathrm{bf16}[64]$: 한 번에 접근하는 데이터의 단위
---
## 3.3 Instruction Set $\Theta^H$

Instruction set $\Theta^H$는 data model $D^H$의 tensor buffer를 수정하며, instruction attribute로 매개변수화되는 **abstract instruction**들의 집합임.

이는 register나 memory를 수정하고 immediate value, register name, memory address 등으로 매개변수화되는 x86의 `mov`, `add` 명령어와 유사함.

**Concrete instruction**은 abstract instruction의 attribute에 구체적인 값을 대입한 인스턴스임.

Concrete instruction은 tensor buffer를 결정론적으로 수정함.

Fig. 3(b)는 $H_{QKV}$의 instruction set $\Theta^{H_{QKV}}$를 나타냄.

### `load_rm` Abstract Instruction

`load_rm`은 다음 세 attribute로 매개변수화됨.

$$
n\in[1,128]
$$

$$
\mathrm{addr}_{in}\in[0,2^{20})
$$

$$
\mathrm{addr}_{out}\in[0,128)
$$

`load_rm`은 HBM $d_0$의 $\mathrm{addr}_{in}$부터 $n$개 row, 즉 $128n$바이트를 읽어 main scratchpad $d_1$의 $\mathrm{addr}_{out}$ row부터 적재하는 data movement instruction임.

구체 명령어

$$
\operatorname{load\_rm}
(n=4,\mathrm{addr}_{in}=0,\mathrm{addr}_{out}=2)
$$

은 다음 data slice 사이에서 데이터를 이동함.

- 입력: $d_0[0:512]$, tensor type `u8[512]`
- 출력: $d_1[2:6]$, tensor type `bf16[4,64]`

각 `bf16` 값은 2바이트이며, 연속된 두 개의 `u8` 값을 bitwise cast(비트 단위로 캐스팅)한 결과임.

따라서 `u8[512]`에서 `bf16[4,64]`로의 변환을 Table 1의 tensor operator로 표현할 수 있음.
> [!NOTE] `load_rm(n=4, addr_in=0, addr_out=2)`는 어떻게 동작할까?
>
> `load_rm`은 HBM $d_0$의 데이터를 main scratchpad $d_1$로 적재하는 명령어임.
>
> 각 attribute의 의미는 다음과 같음.
>
> - $n=4$: 4개의 scratchpad row에 해당하는 데이터를 적재함.
> - $\mathrm{addr}_{in}=0$: HBM의 byte address 0부터 읽음.
> - $\mathrm{addr}_{out}=2$: scratchpad의 2번 row부터 씀.
>
> HBM $d_0$는 byte-addressable 1-D memory이므로, 주소 하나가 1바이트 단위의 `u8` 원소에 대응함.
>
> 반면 scratchpad는 다음과 같이 표현됨.
>
> $$
> d_1=(128,\mathrm{bf16}[64])
> $$
>
> 이는 총 128개의 row가 존재하며, 각 row에 64개의 `bf16` 값이 저장된다는 의미임.
>
> `bf16` 하나는 16비트, 즉 2바이트이므로 한 row의 크기는 다음과 같음.
>
> $$
> 64 \times 2 = 128\text{ bytes}
> $$
>
> 따라서 $n=4$인 경우 필요한 데이터 크기는 다음과 같음.
>
> $$
> 4 \times 128 = 512\text{ bytes}
> $$
>
> 그러므로 HBM에서는 byte address 0부터 512바이트를 읽음.
>
> $$
> d_0[0:512] : \mathrm{u8}[512]
> $$
>
> Scratchpad에서는 2번 row부터 4개의 row, 즉 2~5번 row를 수정함.
>
> $$
> d_1[2:6] : \mathrm{bf16}[4,64]
> $$
>
> HBM에서 읽은 데이터는 처음에는 512개의 `u8` 값으로 표현되므로, 이를 scratchpad의 `bf16[4,64]` 형태로 재구성해야 함.
>
> 먼저 512개의 바이트를 4개의 row, 64개의 값, 값당 2바이트 형태로 묶음.
>
> $$
> \mathrm{u8}[512]
> \xrightarrow{\operatorname{reshape}}
> \mathrm{u8}[4,64,2]
> $$
>
> 이후 마지막 차원의 두 바이트를 하나의 `bf16` 비트 패턴으로 재해석함.
>
> $$
> \mathrm{u8}[4,64,2]
> \xrightarrow{\operatorname{bitcvt}}
> \mathrm{bf16}[4,64]
> $$
>
> 따라서 `load_rm`의 계산 의미는 다음과 같이 표현됨.
>
> $$
> y=\operatorname{bitcvt}(\operatorname{reshape}(x_1))
> $$
>
> 여기서 `reshape`는 데이터의 배치 형태만 변경하며, `bitcvt`는 수치 변환을 수행하는 것이 아니라 동일한 원시 비트 패턴을 `bf16` 타입으로 재해석함.

### `load_rm`의 Abstract Tensor Computation

보다 일반적으로 `load_rm`의 instruction semantics는 다음과 같이 추상 텐서 연산으로 표현할 수 있음.

$$
y=\operatorname{bitcvt}(\operatorname{reshape}(x_1))
$$

입력 텐서와 출력 텐서는 각각 $d_0$와 $d_1$의 data slice임.

- 두 Data slice 주소: $\mathrm{addr}_{in}$과 $\mathrm{addr}_{out}$의 함수
- 적재되는 row 수: $n$의 함수

명령어 속성은 다음 두 집합으로 분류됨.

$$
\alpha=\{n\}
$$

$$
\beta=\{\mathrm{addr}_{in},\mathrm{addr}_{out}\}
$$

- $\alpha$: computational attributes, 계산 속성
- $\beta$: addressing attributes, 주소 속성

이러한 관찰을 바탕으로 명령어 집합의 의미를 표현하는 일반화된 형식을 정의한다.

---

### Generalized Representation for Instruction Set Semantics

Abstract instruction은 두 정수 attribute 집합 $\alpha$와 $\beta$로 매개변수화됨.

Instruction semantics는 다음 요소로 표현됨.

1. Computational attribute $\alpha$에 의해 구체화되는 abstract tensor computation
2. Tensor buffer에 위치하며 addressing attribute $\beta$에 의해 주소가 결정되는 input/output data slice

Exo와 같은 커널 프로그래밍 언어도 이와 유사한 가정으로 custom hardware instruction을 모델링하지만, scalar operator와 Python-like syntax를 사용함.

Scalar는 0-D tensor이므로 `FOR`, `IF`를 포함하는 scalar pseudocode는 원소별 텐서 연산자와 `while`, `select`연산자를 이용해 표현할 수 있음.

Appendix B에서 표현의 일반성을 설명하며, Fig. 15에서는 Intel AMX의 `tdpbusd`와 같은 복합 명령어의 의미도 간결하게 표현할 수 있음을 보임.
> [!NOTE] 스칼라 기반 ISA pseudocode도 tensor operator로 표현할 수 있는 이유
>
> 스칼라는 0-D tensor로 볼 수 있으므로, 일반적인 스칼라 연산도 0-D tensor에 대한 element-wise operator로 표현 가능함.
>
> 예를 들어 다음 스칼라 덧셈은
>
> $$
> c=a+b
> $$
>
> 다음과 같은 tensor operator로 표현할 수 있음.
>
> $$
> c=\operatorname{add}(a,b)
> $$
>
> 또한 scalar pseudocode의 제어 흐름은 다음과 같이 대응됨.
>
> - `FOR` 문 → `while` tensor operator
> - `IF` 문 → `select` tensor operator
>
> 예를 들어
>
> $$
> y=
> \begin{cases}
> a, & x>0 \\
> b, & x\leq0
> \end{cases}
> $$
>
> 는 다음과 같이 표현 가능함.
>
> $$
> y=\operatorname{select}(x>0,a,b)
> $$
>
> 따라서 Intel Intrinsics Guide와 같은 scalar 기반 instruction semantics도 0-D tensor 연산, `while`, `select`의 조합으로 tensor computation 형태로 기술할 수 있음.
>
> 이는 효율적인 구현을 보장한다는 의미가 아니라, 해당 semantics를 tensor operator language로 표현할 수 있다는 의미임.
### Definition 3.4: Abstract Instruction

Abstract instruction $\theta\in\Theta^H$가 $n_\theta$개의 입력 텐서를 다음 data slice에서 읽는다고 한다.

$$
\left.
d_\theta^{(i)}
[I_s^{(i)}:I_e^{(i)}]
\right|_{i=1}^{n_\theta}
$$

출력은 다음 data slice를 수정한다고 한다.

$$
d_\theta^{(0)}
[I_s^{(0)}:I_e^{(0)}]
$$

> [!NOTE] 왜 입력은 $i = 1, ... , n_\theta$ 인데 출력은 $i = 0$인가
> 특별한 수학적 이유가 아닌 저자들이 정한 번호 표기 규칙임. 
> 저자들은 다음처럼 번호를 붙임.
>- i=0i=0i=0: 출력 data slice
>- i=1,…,nθi=1,\ldots,n_\thetai=1,…,nθ: 입력 data slice
>
>왜? 출력은 하나니까 어차피. 그리고 이렇게 하면 아래처럼 입력과 출력의 주소 함수를 하나로 묶어 쓸 수 있음.
>$$
>\left.
>h_\theta^{(i)}
>\right|_{i=0}^{n_\theta}
>$$
>총 개수는 $n_\theta+1$.
>- $h_\theta^{(0)}$: 출력 data slice의 주소
>- $h_\theta^{(1)},\ldots,h_\theta^{(n_\theta)}$: 입력 data slice들의 주소

이 Abstract instruction은 다음 세 요소로 표현된다.

1. Computational attribute $\alpha$로 구체화되는 abstract tensor computation $g_\theta$
2. Addressing attribute $\beta$로 결정되는 $n_\theta+1$개의 data slice address function

$$
\left.
h_\theta^{(i)}
\right|_{i=0}^{n_\theta}
$$

3. Attribute $\alpha$, $\beta$에 대한 validity constraint(유효성 제약 조건) $e_\theta$

### Definition 3.5: Concrete Instruction

Concrete instruction $\theta_{\alpha,\beta}$는 다음 조건이 참일 때 유효한 수정 연산을 나타냄.

$$
e_\theta(\alpha,\beta)=\mathrm{true}
$$

이 명령어는 각 입력 data slice를 다음과 같이 읽는다.

$$
x_i=
d_\theta^{(i)}
[I_s^{(i)}:I_e^{(i)}],
\qquad 1\le i\le n_\theta
$$

그리고 출력 data slice

$$
y=
d_\theta^{(0)}
[I_s^{(0)}:I_e^{(0)}]
$$

를 다음 구체 텐서 연산의 결과로 수정한다.

$$
y=f(x_1,\ldots,x_{n_\theta})
$$

여기서 Concrete tensor computation $f$은 다음과 같다.

$$
f=g_\theta(\alpha)
$$

모든 input/output data slice의 시작·종료 주소는 주소 속성$\beta$로 결정된다.

$$
\forall i\in[0,n_\theta],\qquad
(I_s^{(i)},I_e^{(i)})
=
h_\theta^{(i)}(\beta)
$$

### Definition 3.6: Execution

Concrete instruction의 실행 $\mathcal{E}(\theta_{\alpha,\beta})$은 memory state를 갱신하는 concrete tensor computation임.

$$
M=(d_0,d_1,\ldots)
\quad\longrightarrow\quad
M'=(d'_0,d'_1,\ldots)
$$

각 tensor buffer $d_i$의 갱신 결과는 다음과 같다.

$$
d'_i=
\begin{cases}
\operatorname{upslice}_{[h_\theta^{(0)}(\beta)]}
\left(
d_\theta^{(0)},
g_\theta(\alpha)
\left(
\left.
\operatorname{slice}_{[h_\theta^{(i)}(\beta)]}
(d_\theta^{(i)})
\right|_{i=1}^{n_\theta}
\right)
\right),
&
d_i=d_\theta^{(0)}
\\[6pt]
\operatorname{copy}(d_i),
&
d_i\ne d_\theta^{(0)}
\end{cases}
$$

- Output buffer $d_\theta^{(0)}$: input data slice들에 $g_\theta(\alpha)$를 적용한 결과를 `upslice`하여 갱신함.
- 출력 버퍼가 아닌 나머지 buffer: `copy`를 적용하여 기존 상태를 유지함.
- `slice`, `upslice`, `copy`는 Table 1과 Appendix A의 tensor operator임.
![](Pasted%20image%2020260711195951.png)
> [!NOTE] 왜 출력 버퍼에 `upslice`를 적용할까?
>
> Concrete instruction의 실행은 다음 세 단계로 볼 수 있음.
>
> 1. Input tensor buffer에서 필요한 data slice를 읽음.
>
> $$
> x_i=
> \operatorname{slice}_{[h_\theta^{(i)}(\beta)]}
> \left(d_\theta^{(i)}\right)
> $$
>
> 2. 읽어 온 input data slice들에 instruction computation을 적용함.
>
> $$
> r=
> g_\theta(\alpha)
> (x_1,\ldots,x_{n_\theta})
> $$
>
> 여기서 $r$은 output buffer 전체가 아니라,
> 명령어가 수정할 output data slice 크기의 tensor임.
>
> 3. 계산 결과 $r$을 기존 output buffer의 지정된 위치에 기록함.
>
> $$
> d_i'
> =
> \operatorname{upslice}_{[h_\theta^{(0)}(\beta)]}
> \left(
> d_\theta^{(0)},r
> \right)
> $$
>
> 즉, 전체 실행 흐름은 다음과 같음.
>
> $$
> \text{input slice 읽기}
> \rightarrow
> \text{instruction computation}
> \rightarrow
> \text{output slice 갱신}
> $$
>
> 예를 들어 `load_rm(n=4, addr_in=0, addr_out=2)`에서는 먼저 HBM에서
>
> $$
> \operatorname{slice}_{[0:512]}(d_0)
> $$
>
> 를 읽고, `reshape`와 `bitcvt`를 적용함.
>
> $$
> r=
> \operatorname{bitcvt}
> \left(
> \operatorname{reshape}
> \left(
> \operatorname{slice}_{[0:512]}(d_0)
> \right)
> \right)
> $$
>
> 이후 결과를 scratchpad의 2~5번 row에 기록함.
>
> $$
> d_1'
> =
> \operatorname{upslice}_{[2:6]}(d_1,r)
> $$
>
> 따라서 $d_1[2:6]$만 $r$로 교체되고, 나머지 영역은 기존 값을 유지함.
>
> 논문은 실제 메모리의 부분 write를
> 기존 tensor를 입력받아 일부가 갱신된 새로운 tensor를 반환하는
> tensor operator 형태로 모델링함.
### Fig. 4: `load_rm` 실행

앞서 살펴본 구체 명령어

$$
\operatorname{load\_rm}
(n=4,\mathrm{addr}_{in}=0,\mathrm{addr}_{out}=2)
$$
는 $d_0[0:512]$에서 $d_1[2:6]$으로 512바이트를 적재함.

Fig. 4는 이 명령어의 실행 $\mathcal{E}$를 구체 텐서 연산 그래프로 나타냄. 

![[Pasted image 20260722002349.png|337]]

주황색 노드들은 입력 타입이 `u8[512]`, 출력 타입이 `bf16[4,64]`인 다음 연산을 나타낸다.

$$
g_{\operatorname{load\_rm}}(n=4)
$$

입력 및 출력 data slice address, 즉 `slice`와 `upslice`의 연산자 속성은 다음과 같음.

$$
h_{\operatorname{load\_rm}}^{(1)}
(\mathrm{addr}_{in}=0,\mathrm{addr}_{out}=2)
=
(0,512)
$$

$$
h_{\operatorname{load\_rm}}^{(0)}
(\mathrm{addr}_{in}=0,\mathrm{addr}_{out}=2)
=
(2,6)
$$

---
