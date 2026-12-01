"""
수면 패턴과 생활 습관으로 스트레스 수준을 예측하는 학습 스크립트입니다.

실행 방법:
    python train.py

필요한 라이브러리:
    pandas, scikit-learn, joblib
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans


RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent / "Sleep_health_and_lifestyle_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "stress_model.pkl"
TARGET_COLUMN = "Stress Level"

NUMERIC_FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Systolic BP",
    "Diastolic BP",
    "Heart Rate",
    "Daily Steps",
]
CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Sleep Disorder",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """불필요한 ID를 제거하고 BMI와 혈압 열을 정리합니다."""
    data = data.copy()

    # 개인 식별 번호는 예측에 의미가 없으므로 제거합니다.
    data = data.drop(columns=["Person ID"], errors="ignore")

    # 같은 정상 BMI를 나타내는 두 범주명을 하나로 통합합니다.
    if "BMI Category" in data.columns:
        bmi = data["BMI Category"].astype("string").str.strip()
        data["BMI Category"] = bmi.replace(
            {"Normal Weight": "Normal", "Normal weight": "Normal"}
        )

    # 혈압 문자열(예: 126/83)을 수축기/이완기 혈압 숫자로 분리합니다.
    if "Blood Pressure" in data.columns:
        blood_pressure = data["Blood Pressure"].astype("string").str.extract(
            r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$"
        )
        data["Systolic BP"] = pd.to_numeric(blood_pressure[0], errors="coerce")
        data["Diastolic BP"] = pd.to_numeric(blood_pressure[1], errors="coerce")
        data = data.drop(columns=["Blood Pressure"])

    # 누락된 목표값은 학습에 사용할 수 없으므로 해당 행만 제외합니다.
    if TARGET_COLUMN in data.columns:
        data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
        data = data.dropna(subset=[TARGET_COLUMN])

    return data


def make_preprocessor() -> ColumnTransformer:
    """수치형 결측치/표준화와 범주형 결측치/원-핫 인코딩을 구성합니다."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model_searches(preprocessor: ColumnTransformer) -> dict:
    """모델별 탐색 범위를 반환합니다."""
    model_grids = {
        "선형 회귀": (
            LinearRegression(),
            {"regressor__fit_intercept": [True, False]},
        ),
        "의사결정 트리": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                "regressor__max_depth": [None, 3, 5, 8],
                "regressor__min_samples_leaf": [1, 2, 4],
            },
        ),
        "랜덤 포레스트": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "regressor__n_estimators": [100, 200],
                "regressor__max_depth": [None, 5, 10],
                "regressor__min_samples_leaf": [1, 2],
            },
        ),
        "그래디언트 부스팅": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__n_estimators": [100, 200],
                "regressor__learning_rate": [0.03, 0.1],
                "regressor__max_depth": [2, 3],
                "regressor__min_samples_leaf": [1, 2],
            },
        ),
        "히스토그램 그래디언트 부스팅": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__max_iter": [100, 200],
                "regressor__learning_rate": [0.03, 0.1],
                "regressor__max_leaf_nodes": [15, 31],
                "regressor__l2_regularization": [0.0, 1.0],
            },
        ),
    }

    searches = {}
    for model_name, (regressor, parameter_grid) in model_grids.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("regressor", regressor),
            ]
        )
        searches[model_name] = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="r2",
            cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            n_jobs=-1,
            refit=True,
        )
    return searches


def evaluate_regression_model(model: Pipeline, features: pd.DataFrame, target):
    """평가 데이터에 대한 회귀 지표를 계산합니다."""
    predictions = model.predict(features)
    mse = mean_squared_error(target, predictions)
    return {
        "MAE": mean_absolute_error(target, predictions),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(target, predictions),
    }


def main() -> None:
    """데이터를 학습하고 평가한 후 모델과 분석 결과를 저장합니다."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

    data = prepare_dataset(pd.read_csv(DATA_PATH))
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"데이터에 필요한 열이 없습니다: {sorted(missing_columns)}")

    features = data[FEATURE_COLUMNS].copy()
    target = data[TARGET_COLUMN].astype(float)

    # 목표 점수의 분포를 유지하면서 80%는 학습, 20%는 최종 평가에 사용합니다.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    preprocessor = make_preprocessor()
    searches = make_model_searches(preprocessor)
    fitted_models = {}

    print("모델 학습 및 GridSearchCV 하이퍼파라미터 탐색을 시작합니다.")
    for model_name, search in searches.items():
        search.fit(X_train, y_train)
        fitted_models[model_name] = search.best_estimator_
        print(
            f"{model_name}: 교차 검증 R²={search.best_score_:.4f}, "
            f"최적 파라미터={search.best_params_}"
        )

    # 테스트 점수는 모델 선택에 쓰지 않고, 선택이 끝난 모델들의 최종 비교에만 씁니다.
    results = []
    for model_name, model in fitted_models.items():
        metrics = evaluate_regression_model(model, X_test, y_test)
        cv_r2 = searches[model_name].best_score_
        results.append((model_name, cv_r2, metrics))

    results.sort(key=lambda result: result[1], reverse=True)
    best_model_name, best_cv_r2, best_metrics = results[0]

    print("\n테스트 데이터 성능 비교 (모델 선택 기준: 학습 데이터 교차 검증 R²)")
    print(f"{'모델':<24} {'CV R²':>9} {'MAE':>9} {'MSE':>9} {'RMSE':>9} {'테스트 R²':>11}")
    for model_name, cv_r2, metrics in results:
        print(
            f"{model_name:<24} {cv_r2:>9.4f} {metrics['MAE']:>9.4f} "
            f"{metrics['MSE']:>9.4f} {metrics['RMSE']:>9.4f} "
            f"{metrics['R2']:>11.4f}"
        )

    print(f"\n선택된 모델: {best_model_name} (교차 검증 R²={best_cv_r2:.4f})")
    print(
        "선택 모델 테스트 점수: "
        f"MAE={best_metrics['MAE']:.4f}, MSE={best_metrics['MSE']:.4f}, "
        f"RMSE={best_metrics['RMSE']:.4f}, R²={best_metrics['R2']:.4f}"
    )
    if best_metrics["R2"] < 0.80:
        print("알림: 테스트 R²가 목표인 0.80에 미치지 못했습니다.")
    else:
        print("테스트 R² 목표(0.80 이상)를 달성했습니다.")

    # 이하의 비지도 학습은 데이터 누수를 막기 위해 학습 데이터만으로 적합합니다.
    best_pipeline = fitted_models[best_model_name]
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    X_train_transformed = fitted_preprocessor.transform(X_train)
    X_test_transformed = fitted_preprocessor.transform(X_test)

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    train_clusters = kmeans.fit_predict(X_train_transformed)
    print("\nKMeans 생활 습관 유형 분포 (학습 데이터)")
    print(pd.Series(train_clusters).value_counts().sort_index().to_string())

    # PCA는 설명 분산 95%를 유지하도록 차원 수를 자동으로 결정합니다.
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    pca.fit(X_train_transformed)
    print(
        f"\nPCA 차원 축소: {X_train_transformed.shape[1]}개에서 "
        f"{pca.n_components_}개 차원으로 축소 "
        f"(설명 분산={pca.explained_variance_ratio_.sum():.4f})"
    )

    isolation_forest = IsolationForest(
        contamination="auto",
        random_state=RANDOM_STATE,
    )
    isolation_forest.fit(X_train_transformed)
    test_anomaly_labels = isolation_forest.predict(X_test_transformed)
    anomaly_count = int(np.sum(test_anomaly_labels == -1))
    print(
        f"Isolation Forest: 테스트 데이터 {len(X_test)}개 중 "
        f"{anomaly_count}개를 이상치로 탐지했습니다."
    )

    # 직업별 평균은 학습 데이터에서 계산하여 평가 데이터 정보를 섞지 않습니다.
    occupation_means = (
        data.loc[X_train.index]
        .groupby("Occupation", dropna=False)[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
    )
    print("\n직업별 평균 스트레스 수준 (학습 데이터)")
    print(occupation_means.to_string())

    # 모델 파이프라인 안에 결측치 처리, 표준화, 원-핫 인코딩이 함께 저장됩니다.
    artifact = {
        "model": best_pipeline,
        "preprocessing_pipeline": fitted_preprocessor,
        "best_model_name": best_model_name,
        "cross_validation_r2": best_cv_r2,
        "test_metrics": best_metrics,
        "job_stress_means": occupation_means.to_dict(),
        "kmeans": kmeans,
        "pca": pca,
        "isolation_forest": isolation_forest,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "bmi_mapping": {"Normal Weight": "Normal"},
        "anomaly_label_meaning": {-1: "이상치", 1: "정상"},
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\n모델과 전처리 파이프라인을 저장했습니다: {MODEL_PATH}")


if __name__ == "__main__":
    main()