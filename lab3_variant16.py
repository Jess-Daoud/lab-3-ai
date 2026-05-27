# Лабораторная работа №3
# Вариант 16: Type = 1, признаки {V1, V3}

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import MinMaxScaler

try:
    from imblearn.over_sampling import SMOTE, ADASYN
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False


TRAIN_FILE = "Data_Set_(A+B).xlsx"
CONTROL_FILE = "Data_Set_C.xlsx"
TARGET_TYPE = 1

# Вариант 16: {V1, V3}
FEATURES = [
    "I1", "I2", "I3",
    "gx", "gy", "gz",
    "ax", "ay", "az",
    "N1", "N2", "N3",
    "V1real", "V2real", "V3real"
]


def make_target(data: pd.DataFrame) -> pd.Series:
    """Для варианта 16: класс 1, если Type == 1, иначе 0."""
    return (data["Type"] == TARGET_TYPE).astype(int)


def plot_prediction(y_true, y_pred, title, filename):
    plt.figure(figsize=(12, 5))
    plt.plot(list(y_true), label="Табличное значение")
    plt.plot(list(y_pred), label="Выход нейросети", linestyle="--")
    plt.title(title)
    plt.xlabel("Номер объекта")
    plt.ylabel("Класс")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


def train_and_evaluate(name, x_train, y_train, x_test=None, y_test=None):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    models = [
        MLPClassifier(hidden_layer_sizes=(10,), activation="relu", solver="adam", max_iter=1000, random_state=42),
        MLPClassifier(hidden_layer_sizes=(20,), activation="relu", solver="adam", max_iter=1500, random_state=42),
        MLPClassifier(hidden_layer_sizes=(30, 15), activation="relu", solver="adam", max_iter=2000, random_state=42),
        MLPClassifier(hidden_layer_sizes=(20, 10), activation="tanh", solver="adam", max_iter=2000, random_state=42),
        MLPClassifier(hidden_layer_sizes=(30, 20, 10), activation="relu", solver="adam", max_iter=2500, random_state=42),
        MLPClassifier(hidden_layer_sizes=(20,), activation="logistic", solver="lbfgs", max_iter=2000, random_state=42),
    ]

    best_model = None
    best_f1 = -1
    results = []

    for i, model in enumerate(models, start=1):
        model.fit(x_train, y_train)
        pred_train = model.predict(x_train)

        acc = accuracy_score(y_train, pred_train)
        f1 = f1_score(y_train, pred_train, zero_division=0)
        cv_scores = cross_val_score(model, x_train, y_train, cv=3, scoring="f1")
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        params = model.get_params()
        result = {
            "model": i,
            "hidden_layer_sizes": params["hidden_layer_sizes"],
            "activation": params["activation"],
            "solver": params["solver"],
            "max_iter": params["max_iter"],
            "accuracy": acc,
            "f1": f1,
            "cv_f1_mean": cv_mean,
            "cv_f1_std": cv_std,
        }
        results.append(result)

        print(f"Модель {i}: layers={params['hidden_layer_sizes']}, activation={params['activation']}, solver={params['solver']}")
        print(f"Accuracy={acc:.4f}, F1={f1:.4f}, CV_F1={cv_mean:.4f} ± {cv_std:.4f}")

        if cv_mean > best_f1:
            best_f1 = cv_mean
            best_model = model

    results_df = pd.DataFrame(results)
    print("\nТаблица результатов:")
    print(results_df)

    best_model.fit(x_train, y_train)
    pred_train = best_model.predict(x_train)

    print("\nЛучшая модель:")
    print(best_model)
    print("Confusion matrix:")
    print(confusion_matrix(y_train, pred_train))
    print(classification_report(y_train, pred_train, zero_division=0))

    if x_test is not None and y_test is not None:
        pred_test = best_model.predict(x_test)
        print("\nПроверка на выборке C:")
        print("Accuracy C:", accuracy_score(y_test, pred_test))
        print("F1 C:", f1_score(y_test, pred_test, zero_division=0))
        print(confusion_matrix(y_test, pred_test))
        print(classification_report(y_test, pred_test, zero_division=0))

    return best_model, results_df


# 1. Загрузка данных
Data = pd.read_excel(TRAIN_FILE)
Data_C = pd.read_excel(CONTROL_FILE)

print("Размер Data_Set_(A+B):", Data.shape)
print("Размер Data_Set_C:", Data_C.shape)
print("Столбцы:", Data.columns.tolist())

# 2. Формирование X и Y для варианта 16
X = Data[FEATURES]
Y = make_target(Data)

X_C = Data_C[FEATURES]
Y_C = make_target(Data_C)

print("\nБаланс классов обучающей выборки:")
print(Y.value_counts())
print("\nБаланс классов выборки C:")
print(Y_C.value_counts())

# 3. Обучение без нормализации
best_raw, results_raw = train_and_evaluate("1. Обучение сети на исходных данных", X, Y)
pred_raw = best_raw.predict(X)
plot_prediction(Y, pred_raw, "Исходные данные: табличное значение и выход сети", "plot_raw.png")

# 4. Обучение на сортированных данных
Data_sort = Data.sort_values(by="Type").reset_index(drop=True)
X_sort = Data_sort[FEATURES]
Y_sort = make_target(Data_sort)

best_sort, results_sort = train_and_evaluate("2. Обучение сети на сортированных данных", X_sort, Y_sort)
pred_sort = best_sort.predict(X_sort)
plot_prediction(Y_sort, pred_sort, "Сортированные данные: табличное значение и выход сети", "plot_sort.png")

# 5. Нормализация данных
scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
X_C_norm = scaler.transform(X_C)

best_norm, results_norm = train_and_evaluate("3. Обучение сети на нормализованных данных", X_norm, Y)
pred_norm = best_norm.predict(X_norm)
plot_prediction(Y, pred_norm, "Нормализованные данные: табличное значение и выход сети", "plot_norm.png")

# 6. Балансировка данных SMOTE / ADASYN
if IMBLEARN_AVAILABLE:
    smote = SMOTE(random_state=42)
    X_smote, Y_smote = smote.fit_resample(X_norm, Y)
    best_smote, results_smote = train_and_evaluate("4. Обучение сети на сбалансированных данных SMOTE", X_smote, Y_smote)
    pred_smote = best_smote.predict(X_smote)
    plot_prediction(Y_smote, pred_smote, "SMOTE: табличное значение и выход сети", "plot_smote.png")

    adasyn = ADASYN(random_state=42)
    X_adasyn, Y_adasyn = adasyn.fit_resample(X_norm, Y)
    best_adasyn, results_adasyn = train_and_evaluate("5. Обучение сети на сбалансированных данных ADASYN", X_adasyn, Y_adasyn)
    pred_adasyn = best_adasyn.predict(X_adasyn)
    plot_prediction(Y_adasyn, pred_adasyn, "ADASYN: табличное значение и выход сети", "plot_adasyn.png")

    # 7. Проверка лучшей модели на контрольной выборке C
    # По умолчанию проверяем модель SMOTE. Если ADASYN даст лучше, можно заменить best_smote на best_adasyn.
    pred_C = best_smote.predict(X_C_norm)
    print("\n" + "=" * 70)
    print("Проверка сети на контрольной выборке C")
    print("=" * 70)
    print("Accuracy C:", accuracy_score(Y_C, pred_C))
    print("F1 C:", f1_score(Y_C, pred_C, zero_division=0))
    print(confusion_matrix(Y_C, pred_C))
    print(classification_report(Y_C, pred_C, zero_division=0))
    plot_prediction(Y_C, pred_C, "Контрольная выборка C: табличное значение и выход сети", "plot_control_C.png")
else:
    print("\nБиблиотека imbalanced-learn не установлена.")
    print("Установите её командой: pip install imbalanced-learn")

# 8. Сохранение таблиц результатов
results_raw.to_excel("results_raw.xlsx", index=False)
results_sort.to_excel("results_sort.xlsx", index=False)
results_norm.to_excel("results_norm.xlsx", index=False)

print("\nГотово. Графики и таблицы результатов сохранены в папке проекта.")
