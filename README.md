# SO-101 시연 기반 물체 분류 로봇팔 (D405 · Jetson Orin Nano)

> 손목에 단 **Intel RealSense D405** 깊이 카메라로 쌓여 있는 물체 중 **가장 위 물체**를 찾아 **카메라 정중앙에서 가까이 정밀 측정**하고,
> 사람이 키보드로 보여준 **시연 52개에서 배운 "물체별·상황별 집는 법"**으로 집어서,
> 물체 종류에 따라 **로봇 왼쪽 / 오른쪽**으로 자동 분류하는 SO-101 로봇팔 시스템입니다.
> 인식 모델(인스턴스 세그멘테이션)은 백본 사전학습부터 직접 만들었고, 모든 추론·제어는 **Jetson Orin Nano** 한 대에서 실시간으로 돌아갑니다.

---

## 목차
1. [프로젝트 소개](#1-프로젝트-소개)
2. [시연 영상](#2-시연-영상)
3. [전체 아키텍처](#3-전체-아키텍처)
4. [전체 프로세스](#4-전체-프로세스)
5. [주요 설계 결정과 근거](#5-주요-설계-결정과-근거)
6. [한계와 향후 과제](#6-한계와-향후-과제)

---

## 1. 프로젝트 소개

### 1.1 배경과 목표
제조·물류 현장의 부품 분류·피킹은 단순 반복 작업이지만, 기존 산업용 빈피킹(bin picking)은 고가의 3D 비전 장비, 물체별 CAD 모델, 전문가의 집기 좌표 등록이 필요해 도입 비용이 높고 새 물체나 쌓인·걸친 배치에 대응하기 어렵습니다.

이 프로젝트의 목표는 **저가 로봇팔(SO-101) + 근거리 깊이 카메라(D405) + 엣지 보드(Jetson Orin Nano)** 만으로 다음 세 가지를 보여주는 것입니다.

| 목표 | 내용 |
|---|---|
| **잘 집는다** | 겹쳐 있는 물체 중 맨 위 물체를 찾아 정확히 집는다 |
| **깊이를 구별한다** | 눕힘·세움·쌓임·걸침처럼 높이와 받침이 다른 상황마다 집는 깊이·방향을 다르게 정한다 |
| **클래스를 구별한다** | 물체 종류마다 다른 집는 법을 쓰고, 종류별로 다른 구역에 분류한다 |

### 1.2 핵심 특징
1. **직접 만든 인식 모델** — ImageNet-1K로 사전학습한 CNN 백본(Dell GB10 2대 분산 학습) 위에 YOLOv8 방식의 세그멘테이션 헤드를 붙여, D405로 직접 찍은 데이터로 학습. TensorRT FP16으로 Orin Nano에서 **프레임당 약 15ms**.
2. **근접 정밀 관찰 (정중앙 보정)** — 초기 자세에서 찾은 물체 위로 카메라를 수직 아래, **물체 윗면 150mm** 거리에 오도록 이동(A)한 뒤, 다시 재서 어긋난 만큼 고치기(B)를 반복해 **광축 기준 3mm 안**으로 맞춤.
3. **시연으로 배우는 집기** — 사람이 키보드로 시연한 집기 자세를 "물체 기준 값"(고정 손가락 위치, 깊이/높이 비율, 기울기, 손가락 방향, 벌림)으로 저장하고, 새 물체는 **비슷한 시연들의 가중 중간값**으로 집는 법을 정함. 실패하면 그 자리에서 **정답을 시연해 바로 보완**.
4. **SO-101 비대칭 그리퍼 대응** — SO-101은 손가락 하나만 움직이므로 같은 축으로 닫더라도 고정 손가락이 어느 쪽에 있느냐가 다른 집기가 됨. 닫는 방향을 0~360°(부호 있음)로 다루고, 기울여 집을 때 두 손가락 높이 차이까지 고려.
5. **깊이·상황 인식** — depth로 물체 윗면, 받침면, 쌓임 여부, 윗면 기울기, 윗면 짧은 축·폭을 측정해 상황별 집기에 사용.
6. **자동 분류 + 안전장치 + 모니터링 웹** — 스캔부터 분류까지 연속 자동 동작, 실패 반복 시 건너뛰기·일시정지, 서보 과열 시 냉각, 웹 대시보드로 실시간 상태·성공률·최근 시도 확인(보기 전용).

### 1.3 대상 물체
| 세그멘테이션 클래스 | 물체 | 윗면 크기 × 높이 (눕혔을 때, 측정값) | 분류 구역 |
|---|---|---|---|
| `cls0` | 베이지색 직사각 블록 | 약 23 × 36 mm × 16 mm | 로봇 받침대 바로 **왼쪽** (x 0, y +110 mm) |
| `cls1` | 초록색 PS/2–USB 젠더 | 약 20 × 45 mm × 12 mm | 로봇 받침대 바로 **오른쪽** (x 0, y −110 mm) |

분류 구역은 받침대 바로 양옆이라 초기 자세 카메라 화면(책상 위에서 x ≈ 22~60mm 부터 앞쪽) 밖에 있습니다. 그래서 분류된 물체가 다음 스캔에 보이지 않습니다.

### 1.4 구성
| 구분 | 사용한 것 |
|---|---|
| 로봇팔 | SO-101 follower arm (Feetech STS3215 서보 6개: pan, lift, elbow, wrist_flex, wrist_roll, gripper), USB 직렬 1 Mbps |
| 카메라 | Intel RealSense D405 (그리퍼 몸통에 장착, wrist_roll과 같이 회전), color 848×480 + color에 정렬한 depth, 30 fps |
| 실행 보드 | NVIDIA Jetson Orin Nano Super (JetPack 6 / L4T R36.4.7, Python 3.10, TensorRT 10.3, PyCUDA, pyrealsense2) |
| 백본 사전학습 | Dell Pro Max GB10 2대, PyTorch DDP (NCCL, 200 Gb/s QSFP RoCE) |
| 세그멘테이션 학습 | 개인 PC (PyTorch), 학습 결과를 Orin Nano에서 ONNX → TensorRT로 변환 |
| 모니터링 | Orin Nano 내장 웹 서버 (Python 표준 `http.server`, MJPEG + JSON 폴링), 브라우저로 접속 |

### 1.5 주요 수치 (2026-12-16 기록 기준)
| 항목 | 값 |
|---|---|
| 세그멘테이션 학습 데이터 | D405로 직접 촬영한 313장, 2클래스, 폴리곤 라벨 |
| 백본 사전학습 | ImageNet-1K (128만 장, 1000클래스) val top-1 약 67% |
| 세그멘테이션 추론 시간 | TensorRT FP16, Orin Nano에서 프레임당 약 15ms (중앙값) |
| 카메라–로봇 캘리브레이션 | 그리퍼 끝 터치 8점, RMS 7.1mm (바닥 평면으로 수평 보정 5.6°) |
| 정중앙 보정 | 실제 실행 기록: 대부분 A 직후 7~13mm → B 고치기 1~2번으로 0.1~2.4mm |
| 키보드 시연 | 52개 (cls0 25 · cls1 27, 눕힘·세움·쌓임·걸침) |
| 단일 집기 (`pick.py`) | 45번 중 38번 성공 (84%) |
| 자동 분류 (`auto.py`) | 기록된 12번 모두 성공·분류 |

---

## 2. 시연 영상
<!-- 아래 링크를 실제 영상 주소로 바꿔 주세요 -->
> 🎬 **[시연 영상 보기]**
> 

https://github.com/user-attachments/assets/cb5c2b13-0981-40b4-b89e-09693a5b8897



https://github.com/user-attachments/assets/6aed2da3-c959-456f-a5b7-94e943d38868

---

## 3. 전체 아키텍처

### 3.1 시스템 구성
```mermaid
flowchart LR
    subgraph TRAIN["학습 (오프라인)"]
        GB10["Dell GB10 × 2<br/>ImageNet-1K 백본 사전학습<br/>(PyTorch DDP)"]
        PC["개인 PC<br/>세그멘테이션 학습<br/>(D405 데이터 313장)"]
        GB10 -- "pretrained_cnn_19.pth" --> PC
    end
    subgraph ORIN["Jetson Orin Nano (실시간)"]
        TRT["TensorRT FP16 엔진<br/>instance_segmentation_fp16.engine"]
        APP["제어 프로그램<br/>auto.py · sorter.py · center.py<br/>grasp_calc.py · demo_db.py"]
        WEB["모니터링 웹 서버<br/>:8000"]
        TRT --> APP --> WEB
    end
    PC -- "best_weights.pth → ONNX → TensorRT" --> TRT
    D405["RealSense D405<br/>color + depth 30fps"] -- USB3 --> APP
    APP -- "직렬 1Mbps<br/>목표 각도·속도" --> ARM["SO-101<br/>STS3215 × 6"]
    ARM -- "현재 각도·온도" --> APP
    WEB -- "MJPEG + JSON" --> BROWSER["브라우저 (보기 전용)"]
```

### 3.2 소프트웨어 계층
```mermaid
flowchart TB
    subgraph L1["실행 프로그램"]
        AUTO["auto.py → sorter.py<br/>자동 분류 + 대시보드"]
        PICK["pick.py<br/>한 번씩 집기·비교 실험"]
        DEMO["demo.py<br/>키보드 시연 수집"]
        CAL["calibrate.py<br/>카메라–로봇 보정"]
        REP["pick_report.py / demo_db.py<br/>기록 요약"]
    end
    subgraph L2["판단"]
        CEN["center.py<br/>정중앙 보정 (A + B)"]
        GC["grasp_calc.py<br/>관찰 · 집기 계획 · 실행"]
        DB["demo_db.py<br/>비슷한 시연 → 집기 값"]
    end
    subgraph L3["인식 · 기하 · 동작"]
        VIS["auto.Vision<br/>TensorRT 세그멘테이션 + 물체별 깊이"]
        HM["heightmap.py<br/>로봇 좌표 높이 지도 · 윗면/받침/쌓임"]
        GEO["geometry.py<br/>FK · IK · 카메라↔로봇 · roll"]
        MOT["motion.py<br/>이동 · 그리퍼 · 키보드 조종 · 온도"]
    end
    subgraph L4["장치"]
        CAM["auto.D405Thread"]
        ARMC["auto.Arm (scservo_sdk)"]
    end
    AUTO --> CEN & GC
    PICK --> CEN & GC & DEMO
    DEMO --> CEN & GC
    CEN --> GEO & MOT & VIS
    GC --> DB & HM & GEO & MOT
    CAL --> GEO & MOT & HM
    VIS --> CAM
    HM --> GEO
    MOT --> ARMC
```

### 3.3 폴더·파일 구성
```
so101_last/
├── auto.py              # 진입점 + 기본 모듈: 설정, D405Thread, Streamer, Vision, Monitor, Arm, 초기 자세
├── sorter.py            # 자동 분류 루프 + 모니터링 웹 (Board, Dashboard, 대시보드 페이지)
├── center.py            # 정중앙 보정: 카메라 수직 자세 계산, A 이동, B 측정·보정 (nudge)
├── grasp_calc.py        # 관찰(observe) → 집기 계획(make_plan) → 실행(execute, grip_test, place) + 화면 표시
├── demo_db.py           # 시연 DB: 비슷한 시연의 가중 중간값으로 집기 값 예측
├── demo.py              # 키보드 시연 수집 (one_demo : pick.py 도 같이 씀)
├── pick.py              # 한 번씩 집기 (실시간 계획 표시, 1cm 위 확인, 비교 모드, 실패 시 정답 시연)
├── pick_report.py       # 기록 → 성공률 표 (95% 신뢰구간) + 높이–깊이 그래프
├── geometry.py          # FK/IK, Calibration (카메라↔로봇), 관찰 자세 풀기, roll ↔ 닫는 방향
├── motion.py            # 이동(move, move_exact, safe_move), 정지 대기, 그리퍼, 키보드 조종(Teleop), 온도·접기
├── heightmap.py         # depth → 로봇 좌표 점 → 높이 지도, 물체 crop, 윗면·받침면·쌓임 판정
├── calibrate.py         # 그리퍼 끝 터치로 카메라–로봇 보정 → calibration/cam_to_base.json
├── pick_config.json     # 공통 설정 (클래스 이름·분류 구역, 기울기 후보, 접근 높이, 보정값 ...)
├── calibration/         # my_follower.json (서보), home_pose.json (초기 자세), cam_to_base.json (카메라–로봇), cam_pitch.json
├── instance_segmentation_orin/   # 세그멘테이션 모델: backbone/neck/head/loss/tal/dataset/train/export/추론 코드, dataset_320, onnx 엔진
├── demo_data/           # 키보드 시연 (labels/*.json + images/)
├── pick_data/           # pick.py 시도 기록
├── sort_data/           # 자동 분류 시도 기록
├── center_data/         # 정중앙 보정 기록
└── backup/              # 이전 버전 코드·데이터 보관
```

### 3.4 스레드 구조
| 스레드 | 하는 일 | 규칙 |
|---|---|---|
| **메인** | 모든 판단과 **서보 통신 전부** (읽기·쓰기) | 서보 버스는 메인 스레드에서만 사용. 다른 스레드가 같이 읽으면 목표 위치가 조용히 무시되는 문제가 있었음 |
| 카메라 (`D405Thread`) | color + 정렬된 depth를 계속 받아 가장 최근 한 쌍만 보관 | 받은 배열은 복사해서 사용 |
| 비전 (`Vision`) | 새 프레임마다 TensorRT 세그멘테이션 + 물체별 깊이·3D 위치 | CUDA 컨텍스트를 메인에서 만들어 push/pop |
| 모니터 (`Monitor`) | 영상에 마스크·계획·상태를 그려 웹으로 전송 | 관절은 메인이 저장한 `arm.last` 만 읽음. 보는 사람이 없으면 인코딩 생략 |
| 웹 서버 (`Dashboard`) | MJPEG 영상, `/status` JSON, 시도 사진 제공 | 보드(Board) 값을 잠금으로 복사해서 읽기만 함 |

### 3.5 좌표계 · 기구학 · 캘리브레이션
**좌표계**
- **픽셀** (u, v): D405 color 이미지 848×480
- **카메라** (X 오른쪽, Y 아래, Z 앞) mm: `X = (u − ppx)/fx · Z`, `Y = (v − ppy)/fy · Z` (fx ≈ 435.8, 주점 ≈ (418.0, 229.9))
- **로봇** (x 앞, y 왼쪽, z 위) mm: 원점은 pan 축이 책상과 만나는 점

**기구학 (`geometry.Kinematics`)** — 팔을 옆에서 본 2링크 평면 팔 + pan 회전
- 링크(0° 자세 기준, 앞·위 mm): shoulder_lift→elbow (28.0, 112.6), elbow→wrist_flex (134.9, 5.2), wrist_flex→그리퍼 끝 (159.2, −7.9), 책상에서 shoulder_lift 축 116.6
- 그리퍼 기울기 `pitch = lift + elbow + wrist_flex` (90° = 수직 아래)
- **IK**: 목표점 방향으로 pan을 돌리고, 손목 위치까지 코사인 법칙으로 lift·elbow를 풀고, `wrist_flex = pitch − lift − elbow`

**캘리브레이션 (`calibrate.py`, 결과 `calibration/cam_to_base.json`)**
1. 초기 자세에서 카메라로 물체 윗면 중심을 재고, 키보드로 그리퍼 끝을 그 점에 댐 → 8점
2. 카메라 점 ↔ 그리퍼 끝(FK) 점을 Kabsch(최소제곱 강체 변환)로 맞추면서 pan 방향 부호와 shoulder 축 오프셋을 격자 탐색 → RMS 7.1mm (pan_sign −1, pan_offset 4.5mm)
3. depth 바닥 평면(RANSAC)으로 기울기 5.6° 보정
4. 결과는 **그리퍼에 대한 카메라 위치 (R_gc, t_gc)** 로 저장 → 어떤 자세에서든 `카메라 좌표 → 로봇 좌표 = R_bg·(R_gc·P + t_gc) + t_bg`
5. D405는 wrist_roll과 같이 돌기 때문에 이 값은 **roll이 초기 자세 값일 때만** 맞음 → 모든 관찰은 roll = 초기 자세 값에서 함. roll 방향 부호(roll_sign −1)는 roll을 돌려 이미지 회전으로 측정

### 3.6 인식 모델 — `instance_segmentation_orin/`
| 부분 | 내용 |
|---|---|
| 데이터 | D405 color 848×480 → 320×320 (늘이기, bilinear·안티에일리어싱 없음), 313장, 폴리곤(YOLO 형식) 라벨, 2클래스 |
| 백본 (`backbone.py`) | 직접 설계한 ResNet-34식 CNN: 3×3 stride 2 stem(32ch) + 5단 ResidualBlock(SiLU) 1·3·4·6·3개, 채널 32/64/128/256/512. ImageNet-1K 사전학습 가중치(`pretrained_cnn_19.pth`)에서 분류기만 빼고 불러옴. C3/C4/C5 = 128@40², 256@20², 512@10² |
| 넥 (`neck.py`) | SPPF + PAN (C2f 블록, 위→아래 + 아래→위 경로) → P3/P4/P5 |
| 헤드 (`head.py`) | YOLOv8 방식 분리형 헤드: 박스(DFL, reg_max 16) / 클래스 분기, stride 8·16·32 → 앵커 2100개. Segment: P3에서 프로토타입 마스크 32장(80×80) + 앵커마다 마스크 계수 32개 |
| 손실 (`loss.py`, `tal.py`) | Task-Aligned Assigner(topk 10, α 0.5, β 5)로 정답 배정 → 클래스 BCE, 박스 CIoU, DFL, 마스크 BCE(박스 안, 박스 넓이로 정규화). 가중치 0.5 / 7.5 / 1.5 / 7.5 |
| 학습 (`train.py`) | 120 epoch, batch 64, AdamW(wd 5e-4), lr 백본 1e-4 · 나머지 1e-3, warmup 3 epoch 후 cosine, bf16 autocast(손실은 fp32), 증강: 색 변화 + 좌우 뒤집기 |
| 변환 (`export_onnx_detection.py`, `export_tensorrt.py`) | 전처리를 모델 안에 포함: 입력 = 카메라 원본 uint8 BGR (H×W×3, 크기 자유) → RGB → 320 bilinear → /255. ONNX opset 17 → TensorRT FP16 (입력 프로필 최소 32×32, 최적 480×848, 최대 720×1280) |
| 추론 (`tensorrt_infer.py`, `onnx_infer.py`) | 출력 `output` (1, 4+2+32, 2100), `proto` (1, 32, 80, 80) → numpy 후처리: 신뢰도 0.85 이상, 클래스별 NMS(IoU 0.7), 마스크 조립(계수 × 프로토 → 원본 크기 → 박스 밖 0 → 0.5 임계) |

`auto.Vision`은 물체마다 **마스크 무게중심**, 가장자리 5px를 깎은 마스크 안 **depth 중앙값**, 카메라 좌표 3D 위치를 계산해, 맨 위(카메라에서 중력 방향으로 가장 가까운) 물체부터 정렬합니다.

---

## 4. 전체 프로세스

### 4.1 개발 전체 흐름
```mermaid
flowchart LR
    A["① 데이터 수집<br/>D405 촬영 + 폴리곤 라벨<br/>313장"] --> B["② 백본 사전학습<br/>ImageNet-1K<br/>GB10 × 2 DDP"]
    B --> C["③ 세그멘테이션 학습<br/>120 epoch (PC)"]
    C --> D["④ ONNX → TensorRT<br/>Orin Nano FP16"]
    D --> E["⑤ 카메라–로봇 캘리브레이션<br/>calibrate.py (8점)"]
    E --> F["⑥ 키보드 시연 수집<br/>demo.py (52개)"]
    F --> G["⑦ 한 번씩 집기·검증<br/>pick.py (실패 → 정답 시연)"]
    G --> H["⑧ 자동 분류 운용<br/>auto.py + 모니터링 웹"]
    G -. "부족한 상황 보완" .-> F
```

### 4.2 자동 분류 한 사이클 (`auto.py` → `sorter.run`)
```mermaid
flowchart TD
    S([초기 자세]) --> SCAN["SCAN<br/>물체 위치 (로봇 좌표)<br/>구역 안 · 건너뛴 물체 제외 → 가장 높은 것"]
    SCAN -- 없음 --> WAIT["WAIT<br/>1초 뒤 다시 스캔"] --> SCAN
    SCAN -- 있음 --> CEN["CENTER<br/>A: 카메라 수직 · 150mm 자세로 이동<br/>B: 다시 재고 고치기 (최대 5번, 3mm)"]
    CEN -- "실패 (옆 6mm 넘음)" --> SKIP["건너뜀 목록에 2분"] --> HOME
    CEN --> OBS["관찰<br/>높이 · 받침 · 쌓임 · 기울기 · 짧은 축"]
    OBS --> PLAN["PLAN<br/>비슷한 시연 → 집기 값<br/>후보 → IK · 충돌 · 접근 확인 → 최고 점수<br/>(연속 2번 되면 확정)"]
    PLAN -- "5초 안에 안 됨" --> SKIP
    PLAN --> GRASP["GRASP<br/>집기 전 자세 → 천천히 내려감 → 닫기 → 40mm 들기<br/>그리퍼 각도로 성공 판정"]
    GRASP -- 성공 --> PLACE["PLACE<br/>cls0 → 왼쪽 / cls1 → 오른쪽 구역에 놓기"]
    GRASP -- 실패 --> FAIL["놓고 올림<br/>같은 물체 2번 실패 → 건너뜀<br/>연속 3번 실패 → 일시정지"]
    PLACE --> LOG["기록 (sort_data) · 대시보드 갱신 · 단계별 시간"]
    FAIL --> LOG
    LOG --> HOME([초기 자세로]) --> TEMP{"서보 55℃ 이상?"}
    TEMP -- 예 --> COOL["COOLING<br/>팔을 접고 45℃ 까지 식힘"] --> SCAN
    TEMP -- 아니요 --> SCAN
```

### 4.3 단계별 상세

#### ① 스캔 — `sorter.scan`
- 초기 자세에서 비전 결과 3프레임을 보고, 물체마다 카메라 좌표 → 로봇 좌표로 바꿈
- 제외: 그리퍼 손가락(카메라에서 120mm 안), 작업 범위 밖(|y| > 120mm), 분류 구역 중심 40mm 안, 최근 건너뛴 물체(25mm 안)
- 남은 것 중 **로봇 좌표 z가 가장 높은 물체** 선택 → 그 위치를 정중앙 단계에 그대로 넘김 (다시 재지 않음)

#### ② 정중앙 보정 — `center.center_on_target`
- **카메라 수직 자세**: 광축 방향은 그리퍼 기울기로만 정해지므로, 광축이 수직에 가장 가까운 그리퍼 기울기를 한 번 계산(51.2° → 남는 기울기 1.05°는 카메라가 옆으로 기운 마운트 오차)
- **A (한 번에 이동)**: 그 기울기와 초기 roll을 고정하고 pan·lift·elbow 3개를 Gauss–Newton으로 풀어 "물체가 광축 위 150mm에 오는 자세"를 구함 → 경로 최저 높이를 확인하며 이동 (`safe_move`)
- **B (재고 고치기)**: 그 자리에서 3프레임으로 물체를 다시 재서 광축에서 벗어난 양(옆, 거리)을 구하고, 실제로 읽은 관절로 물체 위치를 다시 계산 → 새 목표 자세를 풀고 **"새 명령 = 지금 명령 + (목표 − 실제 읽은 값)"** 으로 밀어줌(`nudge`). 처짐·데드밴드가 있어도 같은 오차에 머물지 않음
- 멈춤: 옆 3mm 안 + 거리 150±3mm / 최대 5번 / 오차가 8mm 넘게 커지면(다른 물체) / 위치 추정이 40mm 넘게 바뀌면

#### ③ 관찰 — `grasp_calc.observe`
- 물체 주변 depth를 1픽셀 간격으로 로봇 좌표 점으로 바꿔 **128×128mm, 1mm 칸 높이 지도**(칸마다 가장 높은 점) 생성
- `heightmap.target_info`: 윗면 = 물체 점 높이 90번째 백분위 / 맨 윗층 = 윗면부터 10mm 두께 / **받침면** = 맨 윗층 둘레 8mm 띠의 높이 중앙값 / **쌓임** = 맨 윗층이 아니면서 받침보다 5mm 넘게 높고 평평한(기울기 < 0.35) 면이 80mm² 이상 + 윗층 넓이의 10% 이상이면 아래 물체로 보고 받침면을 그 높이로
- **높이** = 윗면 − 받침면, **짧은 축** = 맨 윗층 칸들의 PCA, **폭** = 3~97 백분위 범위, **윗면 기울기** = 윗면 15mm 안 점들의 RANSAC 평면

#### ④ 집기 계획 — `demo_db.predict` + `grasp_calc.make_plan`
- **시연 DB**: 같은 클래스의 성공 시연마다 가중치 `exp(−½[(Δ높이/5)² + (Δ짧은 폭/5)² + (Δ기울기/8)²])`, 쌓임 여부가 다르면 ×0.2. 가중치 합이 1보다 작으면 같은 클래스 전체로 → **고정 손가락 위치(along·perp), 깊이/높이 비율, 기울기, 벌림은 가중 중간값**, **닫는 축(짧은/긴)과 손가락 쪽은 가중 투표**
- **깊이**: `집는 높이 = max(윗면 − 비율×높이, 받침면 + 2mm)`
- **후보**: 닫는 축(투표 순) × 고정 손가락 쪽(0°/180°) × 각도 변화(0, ±12°) × 기울기(시연 값 먼저, 그다음 70/80/90 중 가까운 것)
  - 그리퍼 끝(고정 손가락) 위치 = 물체 중심 + along × 닫는 방향 + perp × 옆 방향
  - 손가락이 벌어져 내려갈 자리(닫는 방향 ±35mm × 옆 ±12mm)에 집는 높이보다 3mm 넘게 높은 다른 것이 있으면 탈락
  - IK가 풀리는지, 관절 범위 안인지, 닫는 방향이 되는 roll이 있는지, 위로 50/40/30mm 접근 자세가 되는지 확인
- **점수**: 시연 기울기와의 차이, 시연에서 쓴 닫는 축·손가락 쪽 비율, 각도 변화, 주변 여유, roll 회전량 → 최고 점수 하나 (argmax라 평균화가 생기지 않음)
- 그 클래스 시연이 없으면 집지 않음. 많이 기운 물체(20° 초과)는 비슷하게 기운 시연이 있을 때만 집음

#### ⑤ 집기 — `grasp_calc.execute`, `grip_test`
- 집기 전 자세(접근 높이 위)로 이동 → 토크를 600으로 낮추고 느린 속도(500)로 내려감 → 목표보다 20mm 넘게 높게 멈추면 "막힘"
- 그리퍼를 토크 500으로 끝까지 닫음 → 멈춘 각도가 4° 초과이고 벌린 각도보다 8° 넘게 닫혔으면 "잡음" → 닿은 각도보다 4° 더 쥐고 40mm 들기 → 그리퍼가 쥐는 값 근처까지 닫혀 버렸으면 "놓침"
- 결과: `held` / `dropped` / `empty` / `not_closed` / `blocked` / `path`

#### ⑥ 분류 — `grasp_calc.place`
- 클래스의 `drop_xyz` (pick_config.json, 받침대 양옆 (0, ±110, 70))에 IK(기울기 90→60°, 실제로는 90°로 닿음) → 경로 최저 높이(놓는 높이 − 15mm)를 확인하며 이동 → 그리퍼 벌림 → 30mm 올림 → 바로 초기 자세로 (구역에서는 이미 올라가 있으므로)

### 4.4 시연 데이터 수집과 정답 보완
- **`demo.py --tag lying|standing|stacked|leaning`**: 정중앙 → 관찰(사진·depth·물체 값 저장) → 시작 자세(물체 중심 40mm 위, 기울기 70°, 짧은 축으로 닫는 방향, 지금 roll과 가까운 쪽, 그리퍼 30°) → 키보드 조종 → Enter → 집기 시험 → `y` 저장 / `r` 다시 / `x` 버림 → 제자리에 놓고 복귀
  - 키: W/S 앞뒤 · A/D 좌우 · R/F 위아래 · Q/E roll · T/G 기울기 · O/C 그리퍼 · 1/2/3 이동 크기(10mm / 2mm / 0.5mm)
- **라벨 (`demo_data/labels/NNNN.json`)**: `obs`(클래스·높이·윗면·받침면·쌓임·기울기·짧은/긴 폭·짧은 축·중심), `grasp_obj`(닫는 방향 phi, along, perp, below, below_frac, 기울기, roll, 벌림, 닫는 축, 손가락 쪽), `grasp_rel_view`(정중앙 자세 그리퍼 기준 상대 위치, FK만 사용), 관절값, 이미지 이름, `source`
- **`pick.py`**: 정중앙 후 계획을 실시간으로 화면에 그림 → `g` 집기 / `v` 1cm 위에서 손가락 위치 확인 / `c` 다시 맞추기 / `d` 바로 시연. **실패하면 `d`로 정답을 시연** → `demo_data`에 `source: pick_fail`로 저장, 실패 기록에 `answer_demo` 번호 연결 → 다음 계획부터 반영
- **비교 실험 모드**: `--mode fixed_depth` (깊이를 늘 같게), `--mode swap_class` (다른 클래스의 시연으로 집기) → `pick_report.py` 로 성공률 비교

### 4.5 모니터링 웹 (`http://<Orin IP>:8000`, 보기 전용)
| 영역 | 내용 |
|---|---|
| 상단 | 상태 배지(SCAN · CENTER · PLAN · GRASP · PLACE · WAIT · PAUSED · COOLING), 가동 시간, 세그멘테이션 ms, fps |
| 실시간 영상 | color(마스크, 고정/움직이는 손가락 계획, 광축 표시) + depth |
| 분류 결과 | 왼쪽(cls0) / 오른쪽(cls1) 분류 개수, 클래스별 시도·실패 |
| 성능 | 성공률, 시도 수, 연속 실패, 물체당 평균 시간, 마지막 사이클 단계별 시간 |
| 지금 물체·계획 | 목표 클래스, 정중앙 오차, 높이·쌓임·기울기, 깊이·고정 손가락 위치·기울기·roll·손가락 쪽, 참고한 시연(개수·가까운 시연 번호), 건너뛴 물체 |
| 팔 | 관절 각도, 서보 온도(45℃ 노랑 · 55℃ 빨강), 일시정지 여부 |
| 최근 시도 | 최근 15번: 결과, 높이, 깊이, 고정 손가락, 기울기, 손가락 쪽, **계획 사진 썸네일** |
| 이벤트 | 성공·실패·건너뛰기·일시정지·냉각 기록 |

구현: `sorter.Board`(메인 스레드가 쓰는 상태) → `Dashboard`(`/` 페이지, `/status` JSON 0.7초 폴링, `/color` `/depth` MJPEG, `/img/NNNN_plan.jpg`).

### 4.6 실행 모드
| 명령 (Orin Nano, `~/so101_last`) | 동작 |
|---|---|
| `python3 auto.py` | 자동 분류 + 모니터링 웹 (`--max N` : N개 분류 후 멈춤) |
| `python3 auto.py --view` | 팔 명령 없이 카메라·검출·관절 화면만 |
| `python3 auto.py --test-zones` | 분류 구역(받침대 양옆) 위로 가서 3초씩 멈춰 보기 (놓지 않음) |
| `python3 pick.py --tag <상황>` | 한 번씩 집기 (`--auto`, `--mode fixed_depth / swap_class`, `--place zone`) |
| `python3 demo.py --tag <상황>` | 키보드 시연 수집 |
| `python3 center.py` | 정중앙 보정만 반복 |
| `python3 calibrate.py` | 카메라–로봇 캘리브레이션 |
| `python3 demo_db.py` / `python3 pick_report.py` | 시연 요약표 / 집기 성공률 표·그래프 |

자동 분류 중 터미널 키: `p` 일시정지·재시작 · `r` 건너뛴 물체 목록 지우기 · `q` 초기 자세로 간 뒤 종료

### 4.7 기록 데이터
| 폴더 | 내용 |
|---|---|
| `center_data/log.jsonl` | 정중앙 1회 = 1줄: A 직후 오차, 고치기마다 옆·거리 오차, 카메라 기울기, 명령·실제 관절 |
| `demo_data/` | `labels/NNNN.json` + `images/NNNN_view.jpg · _depth.png (0.1mm 단위) · _mask.png · _crop.npz` |
| `pick_data/`, `sort_data/` | `log.jsonl` (시도 1회 = 1줄: 물체 값, 계획 값, 참고 시연, 결과, 단계별 시간) + `images/NNNN_view.jpg · _plan.jpg · _depth.png · _crop.npz` |

---

## 5. 주요 설계 결정과 근거
| 결정 | 이유 · 근거 |
|---|---|
| **정중앙에서 가까이 보고 집기** | 초기 자세(약 250mm)에서 바로 집으면 캘리브레이션 각도 오차가 거리만큼 커짐. 150mm에서는 1°당 약 2.6mm로 줄고, D405 depth도 가까울수록 정확. 이전 방식(초기 자세 계산)의 규칙 집기 성공률은 31%였음 |
| **카메라 수직 + roll 고정** | 미지수가 pan·lift·elbow 3개, 조건이 3개(광축 위 x·y, 거리)라 해가 하나로 정해짐. 캘리브레이션이 roll = 초기 자세일 때만 맞기 때문 |
| **B 보정을 "차이만큼 밀기"로** | 목표를 다시 보내면 서보가 0.5° 안(카메라 약 3~4mm)에서 도착으로 보고 멈춰 같은 오차에 머물렀음(실제 기록: 3.0mm에서 3번 정체) |
| **수직(90°)보다 70° 기울여 집기** | 이전 시도 816번 기록에서 90°는 0~21% 성공(대부분 빈손), 70°는 46~58% → 캘리브레이션을 70~80°로 맞춰서 수직일 때 손가락 끝 높이가 어긋남 |
| **닫는 방향을 0~360°로** | SO-101은 손가락 하나만 움직여 실제로 집는 중심이 고정 손가락 쪽으로 치우침. 180° 돌린 자세는 다른 집기 |
| **집는 법을 시연 데이터로** | 물체 기준 값으로 저장하면 시연이 캘리브레이션·FK의 일정한 오차까지 흡수함. 클래스·높이·쌓임·기울기가 비슷한 시연을 골라 쓰므로 상황별로 다르게 집음 |
| **회귀가 아니라 "후보 + 점수 + 하나 고르기"** | 정답이 여러 개(손가락 쪽, 대칭)인 곳을 평균내면 그 사이를 집어 실패함. 산업용 빈피킹도 같은 구조(후보 → 거르기 → argmax) |
| **로봇의 성공을 시연 DB에 넣지 않음** | 늘 중간값으로 집은 결과라 새 정보 없이 중간값만 굳고, 사람의 정답 보완이 묻힘. 로봇의 결과는 기록만 하고(검증·향후 bandit 학습용), 집는 법은 사람 시연으로만 |
| **서보 통신은 메인 스레드만** | 여러 스레드가 같은 직렬 버스를 쓰면 목표 위치가 무시되는 문제를 겪음 |

---

## 6. 한계와 향후 과제
- **대상 물체**: 2클래스, 단단하고 단순한 모양. 처음 보는 모양이나 투명·반사 물체(depth 구멍)는 검증하지 않음
- **기구적 한계**: SO-101은 5자유도라 기울기는 팔이 뻗은 방향으로만 줄 수 있고, 먼 곳(약 240mm 이상)은 수직으로 닿지 않음. 서보 유격·처짐으로 mm 단위 오차가 남음
- **시연 DB의 비교 기준**: 클래스·높이·짧은 폭·기울기·쌓임만 비교 → 팔이 뻗은 거리(처짐 차이)나 옆 물체 배치는 반영하지 않음
- **분류 구역**: 고정 좌표 한 점에 놓으므로 많이 쌓이면 구역이 넘침
- **향후**: 로봇의 시도 결과(성공·실패)로 집기 값 주변을 조금씩 탐색하며 성공 확률을 학습하는 bandit(강화학습) 단계, 여러 시점 2.5D 높이 지도 합치기로 가려짐 보완, 비교 기준에 위치 추가
