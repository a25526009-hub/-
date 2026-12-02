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
from sklearn.cluster import KMeans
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
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent / "Sleep_health_and_lifestyle_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "stress_model.pkl"
TARGET_COLUMN = "Stress Level"
NUMERIC_FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Daily Steps",
]
CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Sleep Disorder",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURE_COLUMNS_WITHOUT_OCCUPATION = [
    column for column in FEATURE_COLUMNS if column != "Occupation"
]


def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """불필요한 식별자와 혈압·심박수 열을 제거하고 BMI 범주를 정리합니다."""
    data = data.copy()
    data = data.drop(
        columns=[
            "Person ID",
            "Blood Pressure",
            "Systolic BP",
            "Diastolic BP",
            "Heart Rate",
        ],
        errors="ignore",
    )

    if "BMI Category" in data.columns:
        bmi = data["BMI Category"].astype("string").str.strip()
        data["BMI Category"] = bmi.replace(
            {"Normal Weight": "Normal", "Normal weight": "Normal"}
        )

    if TARGET_COLUMN in data.columns:
        data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
        data = data.dropna(subset=[TARGET_COLUMN])

    return data


def make_preprocessor(include_occupation: bool) -> ColumnTransformer:
    """수치형 및 범주형 변수의 기존 결측치 처리와 전처리를 구성합니다."""
    categorical_features = (
        CATEGORICAL_FEATURES
        if include_occupation
        else [column for column in CATEGORICAL_FEATURES if column != "Occupation"]
    )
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
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model_searches(preprocessor: ColumnTransformer) -> dict:
    """기존 다섯 회귀 알고리즘의 GridSearchCV 탐색기를 구성합니다."""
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
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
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
            cv=GroupKFold(n_splits=5),
            n_jobs=4,
            refit=True,
        )
    return searches


def evaluate_regression_model(
    model: Pipeline, features: pd.DataFrame, target: pd.Series
) -> dict:
    """평가 데이터에 대한 회귀 지표를 계산합니다."""
    predictions = model.predict(features)
    mse = mean_squared_error(target, predictions)
    return {
        "MAE": mean_absolute_error(target, predictions),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(target, predictions),
    }


def train_model_set(
    model_label: str,
    features: pd.DataFrame,
    target: pd.Series,
    train_groups: np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple:
    """특정 입력 변수 집합에서 다섯 모델을 튜닝하고 최적 모델을 평가합니다."""
    preprocessor = make_preprocessor(include_occupation="Occupation" in features.columns)
    searches = make_model_searches(preprocessor)
    results = []

    print(f"\n[{model_label}] 다섯 알고리즘 학습 및 GridSearchCV 탐색")
    for model_name, search in searches.items():
        search.fit(features, target, groups=train_groups)
        metrics = evaluate_regression_model(search.best_estimator_, X_test, y_test)
        results.append(
            {
                "name": model_name,
                "search": search,
                "model": search.best_estimator_,
                "cv_r2": search.best_score_,
                "metrics": metrics,
            }
        )
        print(
            f"{model_name}: 교차 검증 R²={search.best_score_:.4f}, "
            f"최적 파라미터={search.best_params_}"
        )

    results.sort(key=lambda result: result["cv_r2"], reverse=True)
    print(f"\n[{model_label}] 테스트 데이터 알고리즘 비교")
    print(f"{'모델':<24} {'CV R²':>9} {'R²':>9} {'MAE':>9} {'MSE':>9} {'RMSE':>9}")
    for result in results:
        metrics = result["metrics"]
        print(
            f"{result['name']:<24} {result['cv_r2']:>9.4f} "
            f"{metrics['R2']:>9.4f} {metrics['MAE']:>9.4f} "
            f"{metrics['MSE']:>9.4f} {metrics['RMSE']:>9.4f}"
        )

    best_result = results[0]
    metrics = best_result["metrics"]
    print(
        f"[{model_label}] 선택 모델: {best_result['name']} | "
        f"R²={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}, "
        f"MSE={metrics['MSE']:.4f}, RMSE={metrics['RMSE']:.4f}"
    )
    if metrics["R2"] < 0.80:
        print(f"알림: [{model_label}] 테스트 R²가 목표인 0.80에 미치지 못했습니다.")
    else:
        print(f"[{model_label}] 테스트 R² 목표(0.80 이상)를 달성했습니다.")

    return best_result, results


def main() -> None:
    """두 예측 모델을 학습하고 평가 및 보조 분석 결과를 저장합니다."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

    data = prepare_dataset(pd.read_csv(DATA_PATH))
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"데이터에 필요한 열이 없습니다: {sorted(missing_columns)}")

    features = data[FEATURE_COLUMNS].copy()
    target = data[TARGET_COLUMN].astype(float)

    # 같은 입력값은 한 그룹으로 묶어 학습/평가 데이터 간 중복을 방지합니다.
    groups = pd.util.hash_pandas_object(features, index=False).to_numpy()
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(
        splitter.split(features, target, groups=groups)
    )
    X_train = features.iloc[train_indices]
    X_test = features.iloc[test_indices]
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]
    train_groups = groups[train_indices]
    test_groups = groups[test_indices]

    overlap_count = len(np.intersect1d(train_groups, test_groups))
    print(
        f"학습/테스트 분할 중복 입력 검사: "
        f"{'통과' if overlap_count == 0 else '실패'} (중복 그룹 {overlap_count}개)"
    )
    if overlap_count:
        raise RuntimeError("학습 데이터와 테스트 데이터 사이에 중복 입력이 있습니다.")

    with_occupation, with_occupation_results = train_model_set(
        "직업 포함 모델",
        X_train,
        y_train,
        train_groups,
        X_test,
        y_test,
    )
    without_occupation, without_occupation_results = train_model_set(
        "직업 제외 모델",
        X_train[FEATURE_COLUMNS_WITHOUT_OCCUPATION],
        y_train,
        train_groups,
        X_test[FEATURE_COLUMNS_WITHOUT_OCCUPATION],
        y_test,
    )

    absent_occupations = {"Student", "Other"} - set(data["Occupation"].dropna())
    if absent_occupations:
        print(
            "안내: 학생 또는 기타 직업군은 학습 데이터에 없어 "
            "직업 변수를 제외한 모델을 사용합니다."
        )

    # 비지도 분석은 직업 포함 모델의 학습 데이터 전처리 결과로 유지합니다.
    best_pipeline = with_occupation["model"]
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    X_train_transformed = fitted_preprocessor.transform(X_train)
    X_test_transformed = fitted_preprocessor.transform(X_test)

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    train_clusters = kmeans.fit_predict(X_train_transformed)
    print("\nKMeans 생활 습관 유형 분포 (학습 데이터)")
    print(pd.Series(train_clusters).value_counts().sort_index().to_string())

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

    occupation_means = (
        data.loc[X_train.index]
        .groupby("Occupation", dropna=False)[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
    )
    print("\n직업별 평균 스트레스 수준 (학습 데이터)")
    print(occupation_means.to_string())

    models = {
        "with_occupation": {
            "model": with_occupation["model"],
            "feature_columns": FEATURE_COLUMNS,
            "best_model_name": with_occupation["name"],
            "cross_validation_r2": with_occupation["cv_r2"],
            "test_metrics": with_occupation["metrics"],
        },
        "without_occupation": {
            "model": without_occupation["model"],
            "feature_columns": FEATURE_COLUMNS_WITHOUT_OCCUPATION,
            "best_model_name": without_occupation["name"],
            "cross_validation_r2": without_occupation["cv_r2"],
            "test_metrics": without_occupation["metrics"],
        },
    }
    artifact = {
        "models": models,
        "model": with_occupation["model"],
        "preprocessing_pipeline": fitted_preprocessor,
        "best_model_name": with_occupation["name"],
        "cross_validation_r2": with_occupation["cv_r2"],
        "test_metrics": with_occupation["metrics"],
        "model_comparison": {
            "with_occupation": [
                {
                    "name": result["name"],
                    "cross_validation_r2": result["cv_r2"],
                    "test_metrics": result["metrics"],
                    "best_params": result["search"].best_params_,
                }
                for result in with_occupation_results
            ],
            "without_occupation": [
                {
                    "name": result["name"],
                    "cross_validation_r2": result["cv_r2"],
                    "test_metrics": result["metrics"],
                    "best_params": result["search"].best_params_,
                }
                for result in without_occupation_results
            ],
        },
        "job_stress_means": occupation_means.to_dict(),
        "kmeans": kmeans,
        "pca": pca,
        "isolation_forest": isolation_forest,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "bmi_mapping": {"Normal Weight": "Normal"},
        "anomaly_label_meaning": {-1: "이상치", 1: "정상"},
        "split_overlap_groups": overlap_count,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\n모델과 전처리 파이프라인을 저장했습니다: {MODEL_PATH}")


if __name__ == "__main__":
    main()
