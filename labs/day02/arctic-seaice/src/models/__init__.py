# arctic-seaice models package
# 모델 정의: Persistence(베이스라인), Random Forest(보조), ConvLSTM(주력),
#            3D-CNN(비교), ConvLSTM+U-Net(advanced)
#
# 설계서 §6 참조. 실제 구현은 후속 단계 (D2~) 에서 이루어진다.
#
# 주의: SIC-SST 의존성(유출 위험) — SST를 입력에 쓸 때 설계서 §5의
#       leakage 점검 항목을 반드시 확인할 것.
