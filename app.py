"""개인 수면·생활 습관 정보로 스트레스 지수를 예측하는 CLI입니다."""

import math
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parent / "stress_model.pkl"
OCCUPATIONS = [
    "Accountant",
    "Doctor",
    "Engineer",
    "Lawyer",
    "Manager",
    "Nurse",
    "Sales Representative",
    "Salesperson",
    "Scientist",
    "Software Engineer",
    "Teacher",
    "Student",
    "Other",
]


def ask_number(prompt, *, integer=False, minimum=None, maximum=None):
    """범위와 숫자 형식이 올바를 때까지 숫자를 입력받습니다."""
    while True:
        raw_value = input(prompt).strip()
        try:
            value = int(raw_value) if integer else float(raw_value)
            if not math.isfinite(value):
                raise ValueError
            if minimum is not None and value < minimum:
                raise ValueError
            if maximum is not None and value > maximum:
                raise ValueError
            return value
        except ValueError:
            bounds = []
            if minimum is not None:
                bounds.append(f"{minimum} 이상")
            if maximum is not None:
                bounds.append(f"{maximum} 이하")
            range_message = f" ({', '.join(bounds)})" if bounds else ""
            print(f"올바른 숫자를 입력해 주세요{range_message}.")


def ask_choice(prompt, choices):
    """번호 선택 방식으로 허용된 항목을 입력받습니다."""
    while True:
        print(prompt)
        for index, choice in enumerate(choices, start=1):
            print(f"  {index}. {choice}")
        selection = input("번호를 선택해 주세요: ").strip()
        try:
            selected_index = int(selection)
            if 1 <= selected_index <= len(choices):
                return choices[selected_index - 1]
        except ValueError:
            pass
        print("목록에 있는 번호를 입력해 주세요.")


def collect_features():
    """학습 스크립트와 같은 이름 및 형식으로 입력 데이터를 구성합니다."""
    age = ask_number("나이를 입력해 주세요: ", integer=True, minimum=1, maximum=120)
    gender = ask_choice("성별을 선택해 주세요:", ["Female", "Male"])
    occupation = ask_choice("직업을 선택해 주세요:", OCCUPATIONS)
    sleep_duration = ask_number(
        "하루 평균 수면 시간(시간)을 입력해 주세요: ",
        minimum=0,
        maximum=24,
    )
    quality_of_sleep = ask_number(
        "수면의 질을 입력해 주세요 (1~10): ",
        integer=True,
        minimum=1,
        maximum=10,
    )
    physical_activity = ask_number(
        "신체 활동량(분)을 입력해 주세요: ",
        integer=True,
        minimum=0,
    )
    bmi_category = ask_choice(
        "BMI 범주를 선택해 주세요:",
        ["Normal", "Underweight", "Overweight"],
    )
    daily_steps = ask_number("하루 걸음 수를 입력해 주세요: ", integer=True, minimum=0)

    has_disorder = ask_choice("수면 장애가 있나요?", ["아니요", "예"])
    if has_disorder == "예":
        sleep_disorder = ask_choice(
            "수면 장애 유형을 선택해 주세요:",
            ["Insomnia", "Sleep Apnea"],
        )
    else:
        # 수면 장애가 없는 경우는 학습 데이터에서 사용한 결측값으로 전달합니다.
        sleep_disorder = None

    return {
        "Age": age,
        "Gender": gender,
        "Occupation": occupation,
        "Sleep Duration": sleep_duration,
        "Quality of Sleep": quality_of_sleep,
        "Physical Activity Level": physical_activity,
        "BMI Category": bmi_category,
        "Daily Steps": daily_steps,
        "Sleep Disorder": sleep_disorder,
    }


def load_model_artifact():
    """저장된 직업 포함/제외 모델 아티팩트를 불러옵니다."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or "models" not in artifact:
        raise ValueError("모델 파일에 예측 모델이 포함되어 있지 않습니다.")
    models = artifact["models"]
    required_models = {"with_occupation", "without_occupation"}
    if not isinstance(models, dict) or not required_models.issubset(models):
        raise ValueError("모델 파일에 직업 포함/제외 모델이 모두 필요합니다.")
    for model_key in required_models:
        if "model" not in models[model_key] or "feature_columns" not in models[model_key]:
            raise ValueError(f"모델 파일에 {model_key} 모델 정보가 없습니다.")
    return models


def classify_stress(prediction):
    """예측된 스트레스 지수를 참고용 단계로 분류합니다."""
    if prediction <= 3:
        return "낮음"
    if prediction <= 6:
        return "보통"
    return "높음"


def build_lifestyle_advice(features, prediction):
    """입력한 수면 및 활동 정보와 예측 결과를 바탕으로 조언을 만듭니다."""
    advice = []

    if features["Sleep Duration"] < 7:
        advice.append("수면 시간을 조금씩 늘리고, 매일 비슷한 시간에 자고 일어나 보세요.")
    elif features["Sleep Duration"] > 9:
        advice.append("충분히 쉬면서 규칙적인 수면 시간을 유지해 보세요.")

    if features["Quality of Sleep"] <= 5:
        advice.append(
            "잠들기 전 편안한 루틴을 만들고, 늦은 시간의 카페인과 화면 사용을 줄여 보세요."
        )

    if features["Physical Activity Level"] < 30:
        advice.append("무리하지 않는 범위에서 짧은 걷기 등 신체 활동을 조금씩 늘려 보세요.")

    if features["Daily Steps"] < 7000:
        advice.append("짧은 산책이나 가까운 거리 걷기부터 시작해 하루 걸음 수를 서서히 늘려 보세요.")

    if features["Sleep Disorder"] is not None:
        advice.append(
            "수면 장애가 있다고 응답하셨습니다. 규칙적인 수면 습관을 유지하고, "
            "불편이 계속되면 의료 전문가와 상담해 보세요."
        )

    if prediction > 6:
        advice.append("짧은 휴식과 천천히 호흡하는 시간을 일정 중에 마련해 보세요.")
    elif prediction > 3:
        advice.append("하루 중 짧은 휴식 시간을 정해 두고, 꾸준히 실천해 보세요.")
    else:
        advice.append("현재의 생활 습관 중 도움이 되는 부분을 꾸준히 유지해 보세요.")

    return advice


def main():
    """입력을 받아 적절한 저장 모델로 스트레스 지수를 예측합니다."""
    print("개인 스트레스 지수 예측을 시작합니다.")
    try:
        models = load_model_artifact()
        features = collect_features()
        if features["Occupation"] in {"Student", "Other"}:
            model_info = models["without_occupation"]
            print(
                "안내: 학생 또는 기타 직업군은 학습 데이터가 없어 "
                "직업 변수를 제외한 모델로 예측합니다."
            )
        else:
            model_info = models["with_occupation"]

        input_data = pd.DataFrame(
            [{column: features[column] for column in model_info["feature_columns"]}],
            columns=model_info["feature_columns"],
        )
        prediction = float(model_info["model"].predict(input_data)[0])
    except (FileNotFoundError, ValueError, OSError, EOFError, ImportError, KeyError) as error:
        print(f"예측을 진행할 수 없습니다: {error}")
        return 1

    print(f"\n예측된 개인 스트레스 지수: {prediction:.2f}")
    print(f"스트레스 단계: {classify_stress(prediction)}")
    print("※ 분류 기준은 참고용이며 의학적 진단 기준이 아닙니다.")
    print("\n맞춤형 생활 습관 개선 조언:")
    for item in build_lifestyle_advice(features, prediction):
        print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
