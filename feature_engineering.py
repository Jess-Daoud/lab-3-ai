import numpy as np
import pandas as pd


# ==========================================
# 1. Геометрические параметры робота
# ==========================================

R = 0.040
L = 0.125
theta = np.deg2rad(30)


# ==========================================
# 2. Кинематическая матрица
# ==========================================

def kinematic_matrix(alpha=0.0):

    return np.array([
        [
            -2/3 * np.cos(alpha - theta),
             2/3 * np.sin(alpha),
             2/3 * np.cos(alpha + theta)
        ],
        [
            -2/3 * np.sin(alpha - theta),
            -2/3 * np.cos(alpha),
             2/3 * np.sin(alpha + theta)
        ],
        [
            1/3, 1/3, 1/3
        ]
    ])


# ==========================================
# 3. Расчёт параметров V2
# ==========================================

def calculate_v2(data):

    data = data.copy()

    K = kinematic_matrix()

    # Исходные скорости двигателей
    rpm = data[
    ["V1real", "V2real", "V3real"]
    ].to_numpy(dtype=float)
    # Преобразование об/мин в рад/с
    omega = rpm * (2 * np.pi / 60)
    # Токи двигателей
    currents = data[
        ["I1", "I2", "I3"]
    ].to_numpy(dtype=float)

    # Учёт направления вращения
    signed_currents = (
        np.abs(currents) * np.sign(omega)
    )

    # Матрица преобразования скоростей
    K_velocity = R * K.copy()
    K_velocity[2, :] /= L

    # Расчёт скоростей
    velocities = omega @ K_velocity.T

    data["Vx"] = velocities[:, 0]
    data["Vy"] = velocities[:, 1]
    data["Omega"] = velocities[:, 2]

    # Расчёт интегральных токов
    integrated_currents = signed_currents @ K.T

    data["Ix"] = integrated_currents[:, 0]
    data["Iy"] = integrated_currents[:, 1]
    data["Iphi"] = integrated_currents[:, 2]

    # Суммарный ток
    data["Isum"] = np.abs(currents).sum(axis=1)

    return data


# ==========================================
# 4. Основная программа
# ==========================================

if __name__ == "__main__":

    print("Кинематическая матрица:")
    print(kinematic_matrix())

    # Загрузка датасетов
    Data = pd.read_excel("Data_Set_(A+B).xlsx")
    Data_C = pd.read_excel("Data_Set_C.xlsx")

    # Расчёт V2
    Data = calculate_v2(Data)
    Data_C = calculate_v2(Data_C)

    v2_features = [
        "Vx", "Vy", "Omega",
        "Ix", "Iy", "Iphi", "Isum"
    ]

    print("\nПервые пять наблюдений V2:")
    print(Data[v2_features].head())

    print("\nРазмер выборки A+B:", Data.shape)
    print("Размер выборки C:", Data_C.shape)

    # Сохранение результатов
    Data.to_excel("Data_AB_V2.xlsx", index=False)
    Data_C.to_excel("Data_C_V2.xlsx", index=False)

    print("\nРасчёт V2 завершён.")
