import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from EKF import EKF   # Upewnij się, że EKF.py jest w tym samym katalogu i NIE importuje samo siebie


# =======================
# USTAWIENIA
# =======================

INPUT_CSV = "data/test.csv"
CALIB_CSV = "data/calib.csv"   # <-- DODANE

# Plik z surowym wynikiem EKF (przed cleanem i filtrem)
OUTPUT_RAW = "orientation_test_raw.csv"

# Plik po podstawowym czyszczeniu (bez filtra)
OUTPUT_RAW_SUBMISSION = "submission_test_raw.csv"

# Plik KOŃCOWY (po filtrze, martwej strefie, zaokrągleniu)
OUTPUT_FINAL = "orientation_test_output.csv"

# Parametry filtra
WINDOW = 5            # okno moving average (np. 5 próbek)
ZERO_THRESHOLD = 1    # martwa strefa: |wartość| < 1° -> ustaw 0


# =======================
# FUNKCJE POMOCNICZE
# =======================

def quaternion_to_euler(q):
    """
    Konwersja kwaternionu [w, x, y, z] na roll, pitch, yaw w stopniach.
    """
    w, x, y, z = q

    roll = np.arctan2(2.0 * (w * x + y * z),
                      1.0 - 2.0 * (x**2 + y**2))
    pitch = np.arcsin(2.0 * (w * y - z * x))
    yaw = np.arctan2(2.0 * (w * z + x * y),
                     1.0 - 2.0 * (y**2 + z**2))

    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def unwrap_yaw(yaw_deg):
    """
    Rozwija yaw (w stopniach), żeby wyeliminować przeskoki ±180/±360°.
    """
    yaw_rad = np.radians(yaw_deg)
    yaw_unwrapped_rad = np.unwrap(yaw_rad)
    return np.degrees(yaw_unwrapped_rad)


def basic_clean_df(ids, roll, pitch, yaw):
    """
    Podstawowe czyszczenie kątów:
    - NaN -> 0
    - przycięcie do [-180, 180]
    Zwraca DataFrame w formacie: Id,pitch,roll,yaw
    """
    roll = np.array(roll, dtype=float)
    pitch = np.array(pitch, dtype=float)
    yaw = np.array(yaw, dtype=float)

    roll = np.nan_to_num(roll)
    pitch = np.nan_to_num(pitch)
    yaw = np.nan_to_num(yaw)

    roll = np.clip(roll, -180.0, 180.0)
    pitch = np.clip(pitch, -180.0, 180.0)
    yaw = np.clip(yaw, -180.0, 180.0)

    df = pd.DataFrame({
        "Id": ids,
        "pitch": pitch,
        "roll": roll,
        "yaw": yaw
    })
    return df


def apply_filter(df, window=WINDOW,
                 zero_threshold=0.5,      # próg „lokalny” (0.5°)
                 segment_threshold=5.0):  # próg „segmentowy” (5°)
    """
    Filtr:
    - moving average
    - martwa strefa ±zero_threshold
    - dla roll/pitch: jeśli cały niezerowy fragment ma max < segment_threshold,
      to zerujemy cały fragment.
    """
    df_filt = df.copy()

    for col in ["pitch", "roll", "yaw"]:
        # 1) Moving average
        series = (
            df_filt[col]
            .rolling(window, center=True, min_periods=1)
            .mean()
        )

        values = series.to_numpy()

        if col in ("roll", "pitch"):
            # --- krok A: lokalna martwa strefa ±zero_threshold ---
            values[np.abs(values) < zero_threshold] = 0.0

            # --- krok B: segmentowy próg ---
            active = np.abs(values) >= zero_threshold
            n = len(values)
            i = 0
            while i < n:
                if not active[i]:
                    i += 1
                    continue

                # start fragmentu
                start = i
                while i < n and active[i]:
                    i += 1
                end = i - 1

                seg_max = np.max(np.abs(values[start:end+1]))
                if seg_max < segment_threshold:
                    # cały fragment traktujemy jako szum → zerujemy
                    values[start:end+1] = 0.0

        else:
            # yaw: tylko zwykła martwa strefa
            values[np.abs(values) < zero_threshold] = 0.0

        # zaokrąglenie
        series = pd.Series(values, index=series.index).round(2)
        df_filt[col] = series

    return df_filt


def plot_angles(csv_file):
    """
    Rysuje roll/pitch/yaw z GOTOWEGO pliku (po filtrze).
    """
    data = pd.read_csv(csv_file)

    roll = data["roll"]
    pitch = data["pitch"]
    yaw = data["yaw"]

    plt.figure(figsize=(15, 8))

    plt.subplot(3, 1, 1)
    plt.plot(roll, label="Roll (filtered)")
    plt.title("Roll (filtered)")
    plt.xlabel("Sample index")
    plt.ylabel("Angle [deg]")
    plt.grid()
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(pitch, label="Pitch (filtered)")
    plt.title("Pitch (filtered)")
    plt.xlabel("Sample index")
    plt.ylabel("Angle [deg]")
    plt.grid()
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(yaw, label="Yaw (filtered)")
    plt.title("Yaw (filtered)")
    plt.xlabel("Sample index")
    plt.ylabel("Angle [deg]")
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.savefig("angles_test_filtered.png")
    plt.show()
    print("[OK] Zapisano wykres angles_test_filtered.png")


# =======================
# GŁÓWNA LOGIKA
# =======================

def main():
    print(f"[INFO] Pracuję na pliku TEST: {INPUT_CSV}")
    data = pd.read_csv(INPUT_CSV)

    # 1. Dane czasowe i IMU
    time = data["Time"].values
    gyroData = data[["GyroX", "GyroY", "GyroZ"]].values * np.pi / 180.0  # deg/s -> rad/s
    accData = data[["AccX", "AccY", "AccZ"]].values * 9.81               # g -> m/s^2

    # ==========================================================
    # 2A. KALIBRACJA #1 – z osobnego pliku calib.csv (spoczynek)
    # ==========================================================
    try:
        calib = pd.read_csv(CALIB_CSV)

        gyro_calib = calib[["GyroX", "GyroY", "GyroZ"]].values * np.pi / 180.0
        acc_calib = calib[["AccX", "AccY", "AccZ"]].values * 9.81

        gyro_bias_calib = np.mean(gyro_calib, axis=0)
        acc_bias_calib = np.mean(acc_calib, axis=0) - np.array([0.0, 0.0, 9.81])

        gyroData = gyroData - gyro_bias_calib
        accData = accData - acc_bias_calib

        print("[OK] Kalibracja #1 z calib.csv:")
        print("     gyro_bias_calib:", gyro_bias_calib)
        print("     acc_bias_calib :", acc_bias_calib)

    except FileNotFoundError:
        print(f"[WARN] Nie znaleziono {CALIB_CSV} — pomijam kalibrację #1 i lecę dalej.")
    except KeyError as e:
        print(f"[WARN] Brakuje kolumn w {CALIB_CSV}: {e} — pomijam kalibrację #1 i lecę dalej.")

    # ==========================================================
    # 2B. KALIBRACJA #2 – jak było: pierwsze N próbek testu
    # (czyli „kalibracja 2 razy”)
    # ==========================================================
    num_stationary_samples = min(1000, len(data))

    gyro_bias = np.mean(gyroData[:num_stationary_samples], axis=0)
    gyro_cal = gyroData - gyro_bias

    acc_bias = np.mean(accData[:num_stationary_samples], axis=0) - np.array([0.0, 0.0, 9.81])
    acc_cal = accData - acc_bias

    print("[OK] Kalibracja #2 z początku test.csv:")
    print("     gyro_bias_test:", gyro_bias)
    print("     acc_bias_test :", acc_bias)

    # 3. EKF
    ekf = EKF(
        gyroData=gyro_cal,
        accData=acc_cal,
        time=time
    )
    orientations = ekf.run()  # (N, 4), quaterniony [w, x, y, z]

    # 4. Quaternion -> Euler
    roll_list = []
    pitch_list = []
    yaw_list = []

    for q in orientations:
        roll, pitch, yaw = quaternion_to_euler(q)
        roll_list.append(roll)
        pitch_list.append(pitch)
        yaw_list.append(yaw)

    # 5. Unwrap yaw
    yaw_unwrapped = unwrap_yaw(yaw_list)

    # 6. Id
    if "Id" in data.columns:
        ids = data["Id"].values.astype(int)
    else:
        ids = np.arange(1, len(roll_list) + 1, dtype=int)

    # 7. Zapis surowego wyniku EKF (jeszcze bez clean i filtra)
    df_raw = pd.DataFrame({
        "Id": ids,
        "pitch": pitch_list,
        "roll": roll_list,
        "yaw": yaw_unwrapped
    })
    df_raw.to_csv(OUTPUT_RAW, index=False, float_format="%.6f")
    print(f"[OK] Zapisano surowy wynik EKF do: {OUTPUT_RAW}")

    # 8. Podstawowe czyszczenie -> submission_test_raw.csv
    df_submission_raw = basic_clean_df(ids, roll_list, pitch_list, yaw_unwrapped)
    df_submission_raw.to_csv(OUTPUT_RAW_SUBMISSION, index=False, float_format="%.2f")
    print(f"[OK] Zapisano podstawowe submission (bez filtra) do: {OUTPUT_RAW_SUBMISSION}")

    # 9. Filtr (moving average + martwa strefa) -> ORIENTATION_TEST_OUTPUT.CSV
    df_submission_filtered = apply_filter(df_submission_raw)
    df_submission_filtered.to_csv(OUTPUT_FINAL, index=False, float_format="%.2f")
    print(f"[OK] Zapisano przefiltrowany wynik TEST do: {OUTPUT_FINAL}")

    # 10. Wykresy z pliku końcowego
    plot_angles(OUTPUT_FINAL)


if __name__ == "__main__":
    main()
