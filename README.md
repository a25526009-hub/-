MindCare Predictor – 스트레스 지수 예측 프로그램

1. 프로젝트 소개
본 프로젝트는 수면 패턴과 생활 습관 데이터로 인한 개인의 스트레스 지수를 예측하는 머신러닝 프로그램이다. 사용자가 자신의 생활 습관과 건강 정보를 입력하면 예상 스트레스 지수를 확인하고, 생활 습관과 스트레스의 관계를 파악할 수 있도록 하는 것을 목적으로 한다.

2. 데이터셋
데이터셋: Sleep Health and Lifestyle Dataset
출처: Kaggle
제작자: Laksika Tharmalingam
링크: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
데이터 수: 374개
주요 변수: 나이, 성별, 직업, 수면 시간, 수면의 질, 신체 활동량, BMI, 혈압, 심박수, 하루 걸음 수, 수면 장애
예측 대상: Stress Level(스트레스 지수)

3. 주요 기능
기능 1. 개인의 스트레스 지수 예측
사용자가 입력한 건강 정보와 생활 습관을 바탕으로 머신러닝 모델을 활용하여 개인의 스트레스 지수를 예측한다.

기능 2. 스트레스 수준 분류
예측된 스트레스 지수를 낮음, 보통, 높음의 세 단계로 분류하여 사용자가 자신의 예상 스트레스 수준을 쉽게 파악할 수 있도록 한다.

기능 3. 맞춤형 생활 습관 개선 조언
사용자의 수면 시간, 수면의 질, 신체 활동량, 하루 걸음 수 및 예상 스트레스 수준을 바탕으로 개인 맞춤형 생활 습관 개선 조언을 제공한다.

4. 머신러닝 모델 개발
데이터의 결측치 처리, 불필요한 변수 제거, 범주형 데이터 인코딩 및 표준화를 수행하였다. 전체 데이터를 학습용 80%, 평가용 20%로 분리하였다.
다음과 같은 회귀 알고리즘을 활용하였다.
 Linear Regression
 Decision Tree
 Random Forest
 Gradient Boosting
 Histogram Gradient Boosting
 GridSearchCV를 활용하여 하이퍼파라미터 튜닝을 진행하고, 교차 검증 결과를 바탕으로 최종 모델을 선정하였다.

5. 모델 성능
최종 선정 모델: Histogram Gradient Boosting
교차 검증 R²	0.9265
테스트 R²	0.9182
MAE	0.2517
RMSE	0.4931

직업 제외 최종 모델: Random Forest
교차 검증 R²	0.9252
테스트 R²	0.9013
MAE	0.2399
RMSE	0.5417
학생 및 기타 직업군은 학습 데이터에 해당 직업군이 존재하지 않으므로 직업 변수를 제외한 모델을 활용한다.
두 모델 모두 테스트 데이터에서 R² 0.80 이상의 목표를 달성하였다.

6. 추가 데이터 분석
 K-Means: 생활 습관 유형 분류
 PCA: 데이터 차원 축소
 Isolation Forest: 이상치 탐지

7. 개발 환경
 Python
 Visual Studio Code
 GitHub Copilot
 pandas
 NumPy
 scikit-learn
 joblib

8. 파일 구성
파일명	설명
train.py	데이터 전처리 및 머신러닝 모델 학습
app.py	사용자 입력 및 예측 기능을 제공하는 응용 프로그램
stress_model.pkl	학습된 머신러닝 모델 및 관련 분석 정보
Sleep_health_and_lifestyle_dataset.csv	모델 학습에 사용한 데이터셋
README.md	프로젝트 설명

9. 실행 방법
필요한 라이브러리 설치: py -m pip install pandas numpy scikit-learn joblib
머신러닝 모델 학습: py train.py
응용 프로그램 실행: py app.py

10. 기대 효과 및 한계
사용자가 자신의 생활 습관과 스트레스 수준의 관계를 이해하고 건강한 생활 습관을 형성하는 데 도움을 줄 수 있다. 하지만 제한된 데이터셋으로 인해 개발된 예측 모델이므로 실제 스트레스 수준과 차이가 발생할 수 있다. 이는 전문적인 의학적 진단을 대체할 수 없다.
