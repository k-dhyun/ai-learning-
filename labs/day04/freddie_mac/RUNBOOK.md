# ocean-gpu 실행 가이드

VS Code Remote-SSH로 ocean-gpu에 연결한 터미널에서 실행한다. 모든 경로는 원격 프로젝트 기준이다.

~~~bash
cd ~/work/study/labs/day04/freddie_mac
source .venv/bin/activate
python -m src env
python -m unittest discover -s tests -v
~~~

## 어디서 읽기 시작할까?

1. README.md에서 질문과 A~D 비교군을 확인한다.
2. src/data.py의 month, target, cohort, features를 읽고 tests/test_research.py에서 한 달 차이가 정답을 어떻게 바꾸는지 확인한다.
3. src/model.py의 matrix에서 점수 열을 넣고 빼는 부분을 찾는다. Net.forward는 월별 2개 입력을 시점별 32차원 상태로 바꾼 후 정적 특성과 연결한다.
4. src/report.py에서 하나의 대출에 같은 부트스트랩 가중치를 적용하는 이유를 읽는다. 두 모델을 따로 재표집하면 비교쌍이 깨진다.

## 입력과 환경

- ../../data/MAC/sample_2015.zip부터 sample_2026.zip까지 읽는다. 경로를 바꾸려면 SFLLD_RAW 환경변수 또는 --raw를 쓴다. 원본 ZIP은 읽기 전용으로 다룬다.
- 실행 자료는 31열, 월별 자료는 35열이다. 이름과 순서가 다른 배포본은 먼저 명세를 확인한다. 원본에 다운로드 날짜와 배포 번호가 명시되지 않아 config.json의 해당 값은 unknown으로 두었다.
- /opt/conda/bin/python의 기본 패키지를 상속한 .venv에서 실행한다. 의존성 버전은 requirements.txt와 실행별 manifest.json에 기록한다. 장치 번호는 서버가 설정한 CUDA_VISIBLE_DEVICES를 따른다.
- runs/DEMO는 합성 자료 전용이다. 실제 결론은 runs/SFLLD 안의 결과만 사용한다. 로그, 체크포인트와 개별 예측은 서버 개인 폴더에 보관한다.

## 단계별 실행

~~~bash
python -m src all --demo
python -m src inspect
python -m src prepare
python -m src panel
python -m src all --pilot --model xgb --device cpu
~~~

pilot은 12개월 C·D만 검증하고 최종 평가 집단은 건드리지 않는다. 전체 재현은 아래 한 가지 경로로 실행한다. 동일 실행이 이미 진행 중이면 다시 시작하지 않는다.

~~~bash
nohup bash run.sh > runs/main.log 2>&1 </dev/null & echo $!
tail -f runs/main.log runs/pilot.log runs/xgb.log runs/lstm.log
~~~

- run.sh는 먼저 pilot을 마치고 XGBoost CPU 학습과 LSTM GPU 학습을 동시에 실행한다. CPU 트리 학습은 월차 세 개씩, 월차당 4개 스레드로 제한한다. GPU는 LSTM에 할당한다.
- 256개 배치로 시작한 합성 점검 뒤 본 실험은 4096개 배치를 사용한다. 작은 배치를 반복 실행하는 비용을 줄이려는 선택이다. 설정을 바꿀 때는 config.json의 복사본을 만들고 --config 경로를 지정한다.
- 학습, 검증, 평가, 보고서만 별도로 실행하려면 같은 모델과 장치 옵션을 유지하며 all을 train, validate, evaluate, report로 바꾼다. 실행 폴더를 결정하는 코드·설정·입력 정보가 같으면 .done이 있는 완료 모델은 건너뛴다. 중단된 개별 모델은 해당 시드의 처음부터 다시 학습한다.
- 월차별 검증 AUC 평균으로 모든 비교군에 공통인 트리 수(166·333·500) 또는 epoch(10·20·30)를 고른다. locked.json에 선택값을 남긴다. 최종 평가 결과로 설정을 다시 고르지 않는다.
- 임계값 대신 상위 5% 검토 예산을 고정한다. metrics.csv의 capture5는 상위 5%의 연체 포착률이다. 분자는 상위 5%에서 포착된 양성 수이고 분모는 전체 양성 수다.

## 결과 읽기

각 로그 상단의 runs/SFLLD 경로가 실행 ID이다. 원본 검증 캐시 경로는 data/processed 아래에 있다. 예를 들어 다음 명령으로 기준 실행의 요약표를 만든다.

~~~bash
python audit.py data/processed/25bf743ce0e76816
~~~

- quality.csv는 연도별 연결 상태, flow.csv는 제외 사유, counts.csv는 분할별 사건 수를 담는다.
- 각 실행의 모델명_test_3_6_12_24_36/report.md에서 최종 기여도와 구간을 확인한다. metrics.csv의 test만 공통 시작 월 집단이다. extra는 더 최근 집단이어서 시점별 표본 구성이 서로 다르다.
- XGBoost의 shap.png는 첫 시드 D 모델의 평가 표본 최대 300건을 학습 배경 64건과 비교한다. 가로축은 신용점수, 세로축은 로그 오즈 기여도다.
- errors.csv는 신용점수 50점 구간별 예측과 관측을 집계한다. score_band는 구간의 하한이다. 표본이 적은 구간의 추정치는 불안정할 수 있다.
- sensitivity 설정을 main에서 exclude_payoff 또는 ra로 바꾸면 정상 완납을 제외하거나 RA를 양성으로 보는 별도 재학습 실험이 된다. 주요 실험과 섞지 않는다.

## 기준 실험 검증과 대시보드

아래 명령은 기준 실행 폴더를 사용한다. 새 실행의 경우 각 로그에 표시된 폴더로 변경한다.

~~~bash
X=runs/SFLLD/adabd2d039b17866
L=runs/SFLLD/f3bfe01638a27708
python check_labels.py "$X/data"
python verify_results.py "$X" "$L"
python sensitivity.py "$X" "$L"
python capture.py "$X" "$L"
python dashboard.py "$X" "$L"
~~~

- check_labels.py는 월별 자료에서 사건 ID를 다시 집계하고 LSTM 입력 순서, XGBoost 잔액 비율과 대조한다.
- verify_results.py는 최종 평가 집단이 원본 패널과 같은지 확인하고 scikit-learn으로 ROC-AUC와 AP를 다시 계산한다. 2026년 6월 종료 자료에 맞춘 기준 실험용 검사다.
- sensitivity.py는 정상 완납을 포함해 학습한 모델을 고정한 채 정상 완납 음성을 평가에서만 제외한다. 별도 재학습과 구분한다.
- dashboard.py는 results/25bf743ce0e76816/summary.html을 생성한다. 개인별 예측 자료를 포함하지 않는다.
- 파일 생성 시각은 원격 서버 기준이다. 원본에서 제공하는 Loan Age와 계산 월차가 다른 경우가 있어 설계서에서 정한 최초 상환 예정월을 고정한다. 재조정·유예 이력과 수집 방식의 차이를 추가 검토할 여지가 있다.
- capture.py는 상위 5% 포착률 차이를 대출 ID 기준으로 2,000회 재표집한다. 95% 구간은 보조 분석이며 여러 시점에 대한 동시 검정은 아니다.

## 추가 학습 자료

[STUDY.md](STUDY.md)에서 시간 분할, LSTM의 입력 모양과 학습 루프, 지표 해석을 확인할 수 있다. 실제 전체 학습 없이 빠르게 테스트하려면 python -m src all --demo를 사용한다.
