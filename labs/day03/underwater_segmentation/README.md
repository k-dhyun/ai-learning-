# 수중 영상 색 보정과 의미 분할

같은 U-Net에서 입력 색 보정이 객체별 IoU와 처리 시간에 주는 영향을 측정한다.
A는 원본, B는 Gray-world, C는 LAB L 채널 CLAHE, D는 B 다음 C다.
모델을 조건별로 새로 학습하는 주 실험과 A 모델의 입력만 바꾸는 교차 실험을 구분한다.

## 환경

서버는 이미 설치된 가상환경을 사용한다. GPU 번호는 nvidia-smi로 가용 상태를 확인하고 선택한다.

```bash
ssh ocean-gpu
cd ~/work/study/labs/day03/underwater_segmentation
source ~/work/.venv/bin/activate
nvidia-smi
export CUDA_VISIBLE_DEVICES=3
```

Windows PowerShell에서는 아래처럼 시작한다.

```powershell
Set-Location C:\ocean-ai\work\labs\day03\underwater_segmentation
C:\ocean-ai\.venv\Scripts\Activate.ps1
```

Python 3.11 기준으로 감사·분할·미리보기·집계에는 NumPy와 Pillow(LittleCMS 포함)가 필요하다.
학습·평가에만 PyTorch가 필요하다. 새 환경은 requirements.txt를 참고해 해당 장치용 PyTorch를 준비한다.
자동 장치 선택은 CUDA 우선이며 CPU를 강제하려면 train 또는 evaluate에 `--device cpu`를 붙인다.

## 데이터와 전처리

코드 위치 기준 `../../data/suim` 또는 `../../data/SUIM` 아래 train_val과 TEST의 images 및 masks 바로 아래 파일만 stem으로 연결한다.
[SUIM 공식 범례](https://irvlab.cs.umn.edu/resources/suim-dataset)와 INFO.txt에 따라 RGB 상위 비트를 순서대로 읽는다.
0~7은 BW 물, HD 다이버, PF 수초, WR 난파선, RO 장비, RI 산호·무척추동물, FV 물고기·척추동물, SR 해저·바위다.

```bash
python main.py audit
python main.py split --seed 42
python main.py preview --count 5
```

이미 split.json이 있으면 split은 생략한다. 의도적으로 재생성할 때만 `split --seed 42 --force`를 사용한다.
희귀 클래스부터 해당 이미지들을 섞고 클래스별 목표 수와 남은 자리를 고려해 배정한다.
분할 seed와 모델 seed는 독립이다. 기존 모델은 분할 해시가 바뀌면 평가할 수 없다.

- 실제 감사에서 train_val 1,525쌍, TEST 110쌍이 연결됐다. 중복·누락은 없었다.
- train_val 85개 마스크의 범례 밖 10,095,731픽셀은 채널별 128 미만을 0, 나머지를 255로 양자화한다. 이는 RGB 거리 기준 최근접 범례다. 원래 의미가 일부 달라질 수 있다. 파일별 수는 outputs/audit/audit.json의 issues에 기록한다.
- train_val 37쌍은 마스크가 이미지보다 세로 55픽셀 길었다. 위에서 0~55행을 제외해 비교한 결과 34쌍에서 마스크 경계의 평균 영상 기울기가 오프셋 0~2행에서 최대였다. 공통으로 아래 55행을 메모리에서 제외한다. 일부 정렬 오류가 남을 수 있다. 클래스 수는 이 처리 후 리사이즈 전 기준이다. 다른 크기 불일치는 분할을 중단한다.
- 시드 42에서 학습 1,067장, 검증 229장, 내부 평가 229장이다. TEST는 감사와 최종 평가에서만 읽는다.
- 320×256으로 RGB는 bilinear, 정수 마스크는 nearest로 변환한다. 종횡비 왜곡 가능성이 있다. 미리보기는 학습 이미지에서 A–D, 정답, 원본 위 정답을 차례로 보여준다.
- Gray-world는 전체 채널 평균을 채널 평균(최소 1e-6)으로 나눈 gain을 0.5~2로 제한하고 출력은 0~255로 자른다. 일부 밝은 영역은 포화될 수 있다. CLAHE는 LittleCMS로 LAB 변환 후 8×8 타일, 평균 빈도 대비 2배 제한, 초과분 균등 재분배와 타일 중심 간 이중선형 보간을 사용한다.
- `python main.py preview --gain 0.6 1.8 --clip 2 --tiles 8`처럼 보정값을 지정할 수 있다. train에도 같은 옵션이 있다. 검증으로 선택한 값은 configs/default.json 또는 별도 설정에 고정해 전 조건에 공통 적용한다. 별도 설정 예시는 `python main.py --config configs/default.json train --condition A --seed 42`다.

## 학습과 평가

아래 명령은 두 환경에서 같다. 먼저 A 하나로 시작할 수 있다. 정식 실험은 모든 조건에서 같은 시드 목록(권장 42, 43, 44)을 사용한다.

```bash
python main.py train --condition A --seed 42
python main.py train --condition B --seed 42
python main.py train --condition C --seed 42
python main.py train --condition D --seed 42
python main.py evaluate --condition A --seed 42
python main.py evaluate --condition B --seed 42
python main.py evaluate --condition C --seed 42
python main.py evaluate --condition D --seed 42
python main.py evaluate --cross --condition A --seed 42
python main.py evaluate --cross --condition B --seed 42
python main.py evaluate --cross --condition C --seed 42
python main.py evaluate --cross --condition D --seed 42
python main.py summarize
```

RGB를 255로 나누고 학습 때만 좌우 반전(0.5)을 함께 적용한다. 기본 U-Net 채널은 24/48/96/192다.
동일 seed의 PyTorch 기본 초기화와 데이터 순서를 사용한다. GPU·라이브러리 버전에 따라 수치 차이가 가능하다.
학습 분할의 클래스별 픽셀 수 역제곱근을 평균 1로 맞춰 CE에 적용한다. 희소 클래스 기여를 높이면서 극단적인 가중치를 줄인다.
AdamW(lr 0.001), 배치 8, 최대 50 epoch, 검증 mIoU가 8 epoch 연속 개선되지 않으면 종료한다.
평가는 저장된 설정과 최고 검증 모델을 읽는다. 기존 실행 및 평가 폴더는 덮어쓰지 않는다. 중단된 실행이나 다른 설정은 별도 프로젝트 사본에서 분리해 관리한다.

모든 설정을 확정한 후에만 각 최종 모델당 아래 명령을 한 번 실행한다. B–D도 조건을 바꿔 동일하게 실행하고 다시 집계한다.

```bash
python main.py evaluate --condition A --seed 42 --official-test
python main.py summarize
```

## 결과 읽기

`python main.py summarize`를 실행한 뒤 [HTML 대시보드](outputs/reports/dashboard.html)를 브라우저에서 연다.
설명은 수치 위에 마우스를 올리거나 터치하거나 탭 키로 선택하면 표시된다. 상단에서 실험을 선택하고 클래스 지표, 혼동행렬 단위와 이미지 사례를 전환할 수 있다.
이미지가 내장되어 HTML 파일 하나만 복사해도 된다. 새 평가 후 HTML만 갱신하려면 `python dashboard.py`를 실행한다.
서버에서 갱신한 파일은 로컬 사본에 자동으로 동기화되지 않는다.

모든 파생 파일은 outputs 아래에 있다.

- audit에는 파일별 CSV와 감사 JSON, manifests에는 split.json과 data_manifest.csv, previews에는 PNG와 설정이 저장된다.
- runs/조건/시드에는 설정, 클래스 가중치, history.csv, best.pt, best.json, completed.json이 생성된다.
- evaluations/분할/실험/조건/시드에는 정답 행·예측 열의 confusion.csv, classes.csv, samples.csv, summary.json과 CSV가 생성된다. example은 첫 5장, worst는 해당 정답 클래스가 등장한 이미지 중 IoU 최저 사례다. 사진은 원본, 입력, 정답, 예측 순이다.
- reports/report.md, miou.png, runs.csv, comparison.csv에서 같은 시드의 조건을 비교한다. 서로 다른 분할 해시나 설정은 함께 집계하지 않는다. diagnostic_untrained는 서버에서 미학습 모델로 확인한 출력이며 실험 집계에서 제외된다.

전체 혼동행렬에서 IoU와 Dice를 계산한다. 정답과 예측에 모두 없는 클래스는 null 또는 공란으로 기록하고 평균에서 제외한다. 한쪽에만 있으면 0이다.
miou는 8개, foreground_miou는 BW를 제외한 7개 클래스 평균이다. pixel_accuracy는 전체 픽셀의 정답 비율이다.
시드 표준편차는 표본 기준이며 하나뿐이면 공란이다. 보정·모델 시간은 워밍업 뒤 장당 ms이며 CUDA를 동기화한다. 파일 읽기·리사이즈·장치 전송·argmax는 제외한다. train_s에는 검증도 포함된다.
희귀 클래스의 등장 빈도, 시드별 변동, 추가 처리 시간과 실패 예시를 함께 살핀다. TEST 110장으로 작은 차이를 일반화하기 어렵다.
