# Arctic Sea Ice Concentration Prediction (북극 해빙 농도 예측)

> **연구·교육용 capstone 프로젝트.** 본 시스템은 학술 연구 목적으로만 사용하며,
> **실제 선박 안전 운항을 보장하지 않습니다.**

 university AI bootcamp 팀 프로젝트 — 위성 데이터(SIC·SST·기상) 기반 심층학습 모델로
 북극 해빙 농도(SIC)와 해빙 경계를 예측하고, 웹에서 관측 vs 예측을 비교하는 시스템.

---

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| **목표** | 북극 해빙 농도(SIC) 1/3/7일 단기 예측 + 해빙 경계(15% 등치선) 이동 정량화 |
| **입력** | 위성 SIC, NOAA OISST 해수면 온도, (Advanced) ERA5 기상 |
| **모델** | Persistence(베이스라인), Random Forest(보조), **ConvLSTM(주력)**, 3D-CNN(비교) |
| **평가** | MAE / RMSE / IIEE(해빙 경계) / GPU 메모리 / 학습 시간 |
| **시연** | 정적 HTML 실험 대시보드 (모델 성능 비교, 검증 추이) |
| **기간** | 15일 (3주) — MVP 완성 최우선 |
| **자료 기간** | 2022–2024 학습, 2025 검증, 2026 홀드아웃 평가(12월 20일까지) |

상세 설계는 `work/outputs/arctic_seaice_capstone_design.md` (20개 섹션 + 부록) 참조.

---

## 2. 디렉터리 구조

```
arctic-seaice/
├── data/
│   ├── raw/              # 원본 NetCDF/CSV (보존 — 수정 금지, Git 제외)
│   └── processed/        # 전처리 산출물 (Zarr/NPZ, Git 제외)
├── src/
│   ├── ingest/           # 다운로드 스크립트 + 데이터 인스펙트  ← D1
│   ├── preprocess/       # 전처리 파이프라인 (마스킹·정규화·sliding window)
│   ├── models/           # ConvLSTM, 3D-CNN, Persistence, RF
│   ├── train.py          # 학습 엔트리
│   ├── evaluate.py       # 평가 지표 (MAE/RMSE/IIEE)
│   ├── boundary.py       # 등치선·면적·이동 계산
│   └── infer.py          # 추론 서버 (FastAPI)
├── experiments/          # 실험별 결과 (A~D: SIC only → +SST → +기상 → +바람)
├── checkpoints/          # 모델 가중치
├── web/                  # 로컬 HTML 대시보드 생성기
├── configs/              # YAML 설정 (download.yaml 등)
├── .gitignore
└── README.md
```

> **EDA는 `.ipynb`가 아닌 Python 스크립트**로 제공한다 (프로젝트 정책).
> `src/ingest/inspect_data.py` 가 D1의 첫 번째 작업(보유 데이터 스키마 분석)이다.

---

## 3. 환경 설정

### 3.1 의존성 (설치는 학생이 직접 — 사전 설명 후)

이 저장소는 **의존성을 자동 설치하지 않는다.** 필요한 패키지와 이유는 아래 표와 같다.

```bash
# 가상환경 활성화 (Windows)
C:\ocean-ai\.venv\Scripts\activate

# 핵심 데이터 처리 (이미 설치 확인됨: numpy, pandas, xarray, netcdf4, scipy, torch)
pip install xarray netcdf4 pandas numpy scipy pyyaml

# 다운로드 (ERA5만 필요 — Advanced 단계)
pip install cdsapi requests

# 경계선·기하 (Advanced)
pip install geopandas shapely pyproj
```

> 현재 `.venv`에 확인된 것: numpy 2.4.6, pandas 3.1.2, xarray 2026.9.0, netcdf4 1.7.6,
> scipy 1.17.1, torch 2.11.0+cu128, matplotlib 3.11.2.
> **미확인(학생이 직접 확인)**: `pyyaml`, `requests`, `cdsapi`,
> `geopandas`, `shapely`, `pyproj`.

### 3.2 계정·인증

| 소스 | 필요 항목 | 가입 |
|---|---|---|
| NOAA OISST | 없음 (공개) | — |
| SIC 입력 (`icec`) | NOAA OISST에 포함, 인증 없음 | — |
| ERA5 (CDS) | CDS 계정 + API 토큰 | https://cds.climate.copernicus.eu/ |

> **시크릿은 절대 커밋하지 않는다.** CDS 토큰은 `~/.cdsapi`에 저장한다 (`.gitignore`에서 제외됨).

---

## 4. D1 작업 목록 (설계서 §20.1)

| # | 작업 | 상태 | 담당 스크립트/파일 |
|---|---|---|---|
| 1 | **보유 데이터 구조 분석** (가장 중요) | 스크립트 준비됨 | `src/ingest/inspect_data.py` |
| 2 | 데이터 소스 가입·접근 확인 | 설정 준비됨 | `configs/download.yaml` + `src/ingest/download_*.py` |
| 3 | GPU 서버 예약 | (학생 직접) | 학교 서버 예약 시스템 |
| 4 | 저장소 초기화 | **이 README + 구조 생성됨** | `git init` (학생 직접) |
| 5 | 역할·인터페이스 합의 | (팀 회의) | 설계서 §15 |
| 6 | EDA 첫 플롯 | (다음 단계) | `src/ingest/` EDA 스크립트 |

### 4.1 D1 완료 기준 (체크리스트)

- [ ] 보유 데이터 스키마 문서화 완료 → `inspect_data.py` 실행 결과로
- [ ] NOAA OISST SST/icec 접근 확인 (최소 1개 파일 다운로드 성공)
- [ ] GPU 서버 예약 + CUDA 환경 확인
- [ ] GitHub 저장소 + 디렉터리 구조 생성
- [ ] 팀 역할·인터페이스 합의 완료
- [ ] EDA 첫 플롯(SIC 시계열) 확인

---

## 5. 데이터 소스 요약

> 자료 기간은 2022–2026년이다. 2022–2024년은 학습, 2025년은 검증, 2026년은 홀드아웃 평가에 사용한다. 2026년 자료는 현재 12월 20일까지 공개되어 있다.

| 소스 | 변수 | 해상도 | 기간 | 인증 | 상태 |
|---|---|---|---|---|---|
| **NOAA OISST v2.1** | SST (`sst`), 해빙농도 (`icec`) | 0.25° 일 단위 | 1981~현재 | 없음 | 공개 다운로드 (2022–2026) |
| **NSIDC Sea Ice Index** | 별도 SIC 제품 | 제품별 상이 | 제품별 상이 | Earthdata | 현 구성에서 미사용 |
| **ERA5** (CDS) | 기온·바람·강수 | 0.25° `[확인 필요]` | 1940~현재 | CDS 토큰 | Advanced |
| **Copernicus 해빙** | 두께·이동 | `[확인 필요]` | `[확인 필요]` | Copernicus | Challenge |

다운로드 명령은 연도별 SST와 `icec` 파일을 `data/raw/noaa_oisst/`에 저장한다. 2022–2026 자료는 약 2.67GB이며, 2026년은 최신 제공분까지 내려받는다.

```bash
python src/ingest/download_noaa_oisst.py --years 2022-2026 --variables sst,icec
```

### 5.1 보유 데이터 (원본 보존 — 이동·수정 금지)

| 파일 | 형식 | 내용 |
|---|---|---|
| `work/labs/data/sst.day.mean.2024.nc` | NetCDF | NOAA OISST 일 단위 SST (2024) |
| `work/labs/data/sst.day.mean.2025.nc` | NetCDF | NOAA OISST 일 단위 SST (2025) |
| `work/labs/data/sst.day.mean.2026.nc` | NetCDF | NOAA OISST 일 단위 SST (2026) |
| `work/labs/day02/seaice_cells.csv` | CSV | SIC 셀 (`date,row,column,concentration_raw,surface_type,qa_flag`) |
| `work/labs/day02/busan_sst_grids.csv` | CSV | 부산 근해 SST (컨텍스트 전용 — 북극 분석엔 미사용) |

> **원본은 `work/labs/`에 그대로 둔다.** 이 저장소의 `data/raw/`에는 **사본만** 두고,
> 전처리 결과는 `data/processed/`에 생성한다 (AGENTS.md: 원본 보존).

---

## 6. 사용법

### 6.1 보유 데이터 인스펙트 (D1 작업 1)

```bash
cd C:\ocean-ai\arctic-seaice
python src/ingest/inspect_data.py
```

→ `work/labs/`의 NetCDF·CSV 파일의 차원·좌표·변수명·단위·시간 간격·공간 범위를
출력하고, `experiments/inventory_report.md` 에 스키마 표를 생성한다.
**이 결과가 D1 완료 기준의 "보유 데이터 스키마 문서화"이다.**

### 6.2 데이터 다운로드 (D1 작업 2)

```bash
# 설정 확인 후 소스별 다운로드 (bbox·기간은 configs/download.yaml 에서 조정)
python src/ingest/download_noaa_oisst.py   # OISST (보유분 외 결측 보강)
# SIC 입력은 공개 OISST icec 파일로 함께 다운로드됨
python src/ingest/download_era5.py         # ERA5 (cdsapi + CDS 토큰 필요, Advanced)
```

> 각 스크립트는 `configs/download.yaml`을 읽고 `data/raw/<소스>/`에 저장한다.
> **최소 1개 파일 다운로드 성공**이 D1 완료 기준이다.

### 6.3 전처리·학습·평가

```bash
python src/preprocess/build_dataset.py                # 60°N 이상, 약 1° 격자로 축소
python src/train.py --config configs/train.json       # ConvLSTM 학습
python src/evaluate.py --checkpoint checkpoints/convlstm_best.pt  # 2026 홀드아웃 + Persistence 비교
```

전처리 결과는 `data/processed/arctic_oisst.npz`, 가중치는 `checkpoints/convlstm_best.pt`,
실제 평가값은 `experiments/convlstm_2022_2025/metrics.json`에 저장된다.
SIC MAE/RMSE는 percentage point 단위로, IIEE는 위도별 셀 면적을 반영한 일평균 km²로 계산한다. 평가 결과에는 Persistence와 ConvLSTM을 함께 기록한다.
지도 기반 관측·예측 비교와 추론 서버는 아직 구현 대상이다.

```bash
python web/app.py
```

명령을 실행하면 `web/dashboard.html`을 만들고 기본 브라우저에서 연다. 외부 패키지나 네트워크 연결은 필요 없다.

---

## 7. 협업 규칙 (AGENTS.md 준수)

- **Git 변경 검토·커밋·Push는 학생이 직접** 수행한다. (에이전트는 코드 작성·로컬 테스트까지)
- **원본 데이터는 보존**한다. 전처리 결과는 별도 폴더(`data/processed/`)에 생성.
- **추가 설치·외부 전송·비용 작업·파일 삭제**는 영향을 설명하고 사전 허락을 받는다.
- **정직한 한계 고지**: NOAA OISST `icec`를 SIC 대체 입력으로 사용하는 점, 2026년 자료가 12월 20일까지인 점, 연구용 범위를 명시.
- **임의 수치 생성 금지**: 성능 수치는 실제 실험 후 `experiments/*/metrics.json`에 기록.

---

## 8. 확인 필요 항목 (부록 A — 제출 전 재확인)

| 항목 | 확인 방법 |
|---|---|
| NOAA OISST v2.1 해상도·기간·변수명 | NOAA PSL 공식 페이지 |
| NOAA OISST `icec` 대체 사용 한계 | NOAA PSL 공식 페이지 |
| ERA5 변수명·해상도·cdsapi 사용법 | Copernicus CDS 문서 |
| Copernicus 해빙 두께·이동 제품 | Copernicus Marine 제품 카탈로그 |
| EPSG 코드(EASE-Grid·stereographic) | epsg.io / ESRI 문서 |
| IIEE 정의·공식 | Goessling et al. (2016) 논문 원문 |
| 선행 연구·기존 서비스 링크 | 각 논문·서비스 공식 페이지 |
| PyTorch AMP·BF16 지원 버전 | PyTorch 공식 문서 |

> **최종 제출 전, 위 항목의 실제 링크를 검색해 첨부하고 `[확인 필요]` 표시를 제거할 것.**

---

## 9. 라이선스·면책

- 본 프로젝트는 **연구·교육용**이며, 실제 항해·선박 안전 운항 판단에 사용할 수 없다.
- 데이터 출처의 라이선스(NOAA 공개, Copernicus CDS)를 준수한다.
- 성능 수치는 실제 실험 결과만 기록하며, 임의 수치를 생성하지 않는다.
