# 실험 코드를 읽는 순서

먼저 12개월 차에 상환 이력을 사용하는 두 모델 C와 D를 비교해 보자. 학습 목표는 다음 12개월에 첫 중대 연체가 발생하는지 예측하는 것이다. 실행 파일과 월별 파일은 같은 대출 ID로 연결된다.

## 1. 날짜로 입력과 정답 나누기

src/data.py의 build는 행이 누락된 대출을 알아보기 위해 월별 기록을 달력 기준 표에 채운다. 첫 상환 예정월이 2021년 12월이면 2022년 1월은 2개월 차다. 연월 정수끼리 빼면 202201 − 202112가 89가 되므로 월 단위 일련번호로 바꾼다.

~~~python
# month(202201) - month(202112) + 1은 2다.
m = month(report_date) - month(first_payment_date) + 1

# 인덱스는 0에서 시작한다. t=12일 때 이력은 0~11, 정답은 12~23이다.
history = status[:t]
future = status[t:t+12]
~~~

대출이 일찍 끝난 경우에는 단순히 future의 최댓값으로 정답을 만들 수 없다. target 함수는 매월 최초로 발견되는 사건, 완납, 미확인 상태를 구분한다. 예를 들어 14개월 차부터 행이 누락되면 12개월 차의 정답을 음성으로 간주할 근거가 없다.

## 2. 한 변수를 제거하는 실험

src/model.py의 matrix에서 C와 D는 같은 행을 가지고 시작한다. D에만 score 열을 더한다. 월차별로 분리한 뒤 한쪽에서 점수가 없는 대출을 제거하면 두 모델이 서로 다른 대출을 평가하게 된다. 그래서 결측 점수는 공통 패널 생성 단계에서 제외한다.

~~~python
# 이 코드는 비교군의 입력 차이를 검증한다.
c = matrix(frame, 'C', True)
d = matrix(frame, 'D', True)
pd.testing.assert_frame_equal(c, d.drop(columns='score'))
~~~

XGBoost는 이력의 최대 연체 단계와 최장 연속 연체 기간 등 요약값을 트리 분기에 사용한다. LSTM은 요약 전의 월별 순서를 입력받는다. 두 알고리즘은 이력 표현까지 다르므로 주 분석에서는 알고리즘 내부의 C와 D를 비교한다.

## 3. PyTorch 학습을 한 배치씩 따라가기

src/model.py의 Net과 neural에 해당한다. B는 현재 배치의 대출 수, T는 관측 개월 수, P는 범주 변수를 변환한 최초 조건의 열 수다.

~~~python
# seq는 [B, T, 2]다. 마지막 축은 매월 연체 단계와 원금 대비 잔액이다.
_, (h, _) = self.rnn(seq)

# LSTM 마지막 은닉 상태 h[-1]의 크기는 [B, 32]다.
# 정적 특성 x와 가로 방향으로 연결해 [B, 32 + P]를 만든다.
combined = torch.cat((h[-1], x), dim=1)

# Linear는 내부적으로 combined @ weight.T + bias를 계산한다.
# 출력 [B, 1]에서 마지막 축만 없애 배치 크기가 1이어도 모양을 유지한다.
logits = self.head(combined).squeeze(1)
~~~

~~~python
# PyTorch는 기본적으로 기울기를 누적하므로 새 배치 계산 전에 초기화한다.
opt.zero_grad(set_to_none=True)
# BCEWithLogitsLoss는 로짓을 받으므로 여기에서 sigmoid를 다시 적용하지 않는다.
err = loss(net(X[i], S[i]), Y[i])
# 역전파는 각 가중치가 오차에 미치는 변화율을 계산한다.
err.backward()
# Adam이 변화율을 이용해 파라미터를 갱신한다.
opt.step()
~~~

로그에 출력되는 epoch별 손실은 마지막 미니배치 값이다. 학습 횟수를 고를 때는 검증 자료 전체의 ROC-AUC를 사용한다. 평가 시에는 torch.no_grad()에서 sigmoid를 적용하고 세 시드의 예측 확률을 평균한다.

## 4. 한 가지 성능 지표로 결론 내리지 않기

- ROC-AUC는 무작위 양성 한 건과 음성 한 건에서 양성에 더 높은 점수를 줄 확률로 해석할 수 있다. 동점은 절반만 반영한다.
- AP는 위험 점수가 높은 순서대로 살펴보면서 실제 연체를 얼마나 정밀하게 찾는지 요약한다.
- Brier 점수는 확률과 0·1 정답 사이의 평균제곱오차다. 작을수록 좋다.
- 상위 5% 포착률은 검토할 대출 수가 제한된 상황을 보여준다. 36개월 XGBoost에서 실제 연체 204건 중 C는 112건, D는 105건을 찾았다. 전체 순위 지표가 좋아져도 이 지표는 낮아질 수 있다.

## 5. 결과를 직접 다시 읽는 짧은 연습

프로젝트 폴더에서 가상환경을 활성화한 뒤 Python에서 실행한다.

~~~python
import pandas as pd
from pathlib import Path

run = Path('runs/SFLLD/adabd2d039b17866')
# 시드 3개의 평균 확률이 저장된 평가 파일을 불러온다.
f = pd.read_parquet(run / 'xgb_36/test.parquet').query("split == 'test'")
# 상위 5%만 골라 연체 건수를 센다. 공통 평가 집단의 크기는 24,391이다.
for g in ('C', 'D'):
    detected = f.nlargest(1220, g).y.sum()
    print(g, detected, detected / f.y.sum())
~~~

기준 실험의 최종 평가 수치를 보고 학습 조건을 다시 고르면 평가 자료가 검증에 섞인다. 조건을 바꾸는 학습 연습에는 val.parquet을 사용하자.
