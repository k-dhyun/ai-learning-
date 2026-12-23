# 보유 데이터 인스펙트 보고서 (D1 작업 1)

- 생성 시각: 2026-12-22T16:31:51
- 스캔 폴더: `C:\ocean-ai\work\labs`
- 파일 수: 5

> 원본은 읽기 전용으로 분석했다. 이 보고서는 스키마 문서화 목적이다.

## `sst.day.mean.2024.nc`

- 종류: netcdf  /  크기: 448.9 MB
- 차원: `{'time': 366, 'lat': 720, 'lon': 1440}`
- 좌표: ['time', 'lat', 'lon']
- 데이터 변수: ['sst']
- 시간 범위: ['2024-01-01T00:00:00.000000000', '2024-12-31T00:00:00.000000000']  (개수: 366)
- 위도 범위: [-89.875, 89.875]
- 경도 범위: [0.125, 359.875]
- 변수 메타:
  - `sst`: dims=['time', 'lat', 'lon'], units=degC, long_name=Daily Sea Surface Temperature

## `sst.day.mean.2025.nc`

- 종류: netcdf  /  크기: 452.9 MB
- 차원: `{'time': 365, 'lat': 720, 'lon': 1440}`
- 좌표: ['time', 'lat', 'lon']
- 데이터 변수: ['sst']
- 시간 범위: ['2025-01-01T00:00:00.000000000', '2025-12-31T00:00:00.000000000']  (개수: 365)
- 위도 범위: [-89.875, 89.875]
- 경도 범위: [0.125, 359.875]
- 변수 메타:
  - `sst`: dims=['time', 'lat', 'lon'], units=degC, long_name=Daily Sea Surface Temperature

## `sst.day.mean.2026.nc`

- 종류: netcdf  /  크기: 439.0 MB
- 차원: `{'time': 354, 'lat': 720, 'lon': 1440}`
- 좌표: ['time', 'lat', 'lon']
- 데이터 변수: ['sst']
- 시간 범위: ['2026-01-01T00:00:00.000000000', '2026-12-20T00:00:00.000000000']  (개수: 354)
- 위도 범위: [-89.875, 89.875]
- 경도 범위: [0.125, 359.875]
- 변수 메타:
  - `sst`: dims=['time', 'lat', 'lon'], units=degC, long_name=Daily Sea Surface Temperature

## `seaice_cells.csv`

- 종류: csv  /  크기: 170.0 B
- 행×열: 4 × 6
- 컬럼(이름: dtype):
  - `date`: str
  - `row`: int64
  - `column`: int64
  - `concentration_raw`: int64
  - `surface_type`: int64
  - `qa_flag`: int64
- 날짜 컬럼 `date` 범위: ['2024-07-24 00:00:00', '2024-07-24 00:00:00']
- 샘플 행 (앞 5개):
  - {'date': '2024-07-24', 'row': 155, 'column': 111, 'concentration_raw': 255, 'surface_type': 200, 'qa_flag': 0}
  - {'date': '2024-07-24', 'row': 155, 'column': 112, 'concentration_raw': 0, 'surface_type': 50, 'qa_flag': 132}
  - {'date': '2024-07-24', 'row': 156, 'column': 111, 'concentration_raw': 55, 'surface_type': 50, 'qa_flag': 128}
  - {'date': '2024-07-24', 'row': 156, 'column': 112, 'concentration_raw': 32, 'surface_type': 50, 'qa_flag': 128}

## `busan_sst_grids.csv`

- 종류: csv  /  크기: 30.3 KB
- 행×열: 1008 × 4
- 컬럼(이름: dtype):
  - `date`: str
  - `latitude`: float64
  - `longitude`: float64
  - `sst_c`: float64
- 날짜 컬럼 `date` 범위: ['2024-07-21 00:00:00', '2024-07-27 00:00:00']
- 샘플 행 (앞 5개):
  - {'date': '2024-07-21', 'latitude': 33.125, 'longitude': 128.125, 'sst_c': 27.87}
  - {'date': '2024-07-21', 'latitude': 33.125, 'longitude': 128.375, 'sst_c': 27.86}
  - {'date': '2024-07-21', 'latitude': 33.125, 'longitude': 128.625, 'sst_c': 27.65}
  - {'date': '2024-07-21', 'latitude': 33.125, 'longitude': 128.875, 'sst_c': 27.25}
  - {'date': '2024-07-21', 'latitude': 33.125, 'longitude': 129.125, 'sst_c': 26.82}

## 다음 단계

1. SIC CSV(`seaice_cells.csv`)의 `row/column` → 위경도 매핑 규칙 확정.
2. `concentration_raw`의 단위(0~1 vs 0~100%)와 `qa_flag` 의미 확인.
3. OISST NetCDF의 변수명·단위를 전처리 파이프라인(`src/preprocess/`)에 반영.
4. 2025 공백(보유 SST 2024·2026 사이)을 보간하지 않는지 재확인 (설계서 §4.2).
