# Part 4: Model Performance Analysis from out.txt

This section provides a detailed analysis of the experimental runs recorded in `out.txt`. It breaks down how the models work, interprets the metrics generated during evaluation, and explains which model is best and why for each of the four NASA C-MAPSS sub-datasets.

---

## 4.1 Overview of Experimental Logs in `out.txt`
The output file `out.txt` captures the console execution of the comparative evaluation script `compare_all_models.py` across all four C-MAPSS sub-datasets. The logs provide:
1. **Engine and Sequence Counts**: Shows how many engines were evaluated in each test set and the total sliding window sequences generated.
2. **Deterministic Evaluation**: Prints the raw and physics-calibrated Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) for each of the five models.
3. **Reasoning Layer Outputs**: Details the computed confidence thresholds (P33 and P66) and the maintenance priority distributions for each model configuration.

---

## 4.2 Comprehensive Dataset-Specific Model Comparisons

### 4.2.1 Dataset FD001 (1 Operating Condition, 1 Fault Mode)
The test set consists of 100 engines, producing 10,196 sequence windows. The results for FD001 are as follows:

| Model | Parameters | Inference Time (ms) | Raw MAE | Raw RMSE | Physics MAE (Monotonic) | Physics RMSE (Monotonic) | Physics MAE (Strict) | Physics RMSE (Strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM** | 22,849 | 21.05 | **11.2679** | **15.3502** | 11.4703 | 16.0005 | 46.4785 | 57.5234 |
| **BiLSTM** | 66,337 | 37.44 | 11.3652 | 15.9711 | 12.1336 | 16.9927 | **45.1713** | **56.4424** |
| **CNN-LSTM** | 29,281 | 17.19 | 11.6649 | 15.9813 | **11.5130** | **15.7957** | 45.7282 | 56.8111 |
| **Hybrid Attention** | 62,449 | 34.74 | 12.0622 | 15.9405 | 12.2131 | 16.9097 | 45.7106 | 56.8969 |
| **GRU** | 17,345 | 18.23 | 16.1691 | 21.1438 | 16.4920 | 21.3373 | 57.1998 | 66.5952 |

#### Best Model and Rationale:
- **Best Model**: **LSTM (Baseline)** (Raw MAE = 11.2679).
- **Why**: FD001 is a simple, single-condition, single-fault dataset. The degradation trajectory is highly linear and monotonic. The baseline LSTM is capable of modeling this single-fault, single-condition dataset effectively. Complex models like **Hybrid Attention** are slightly overparameterized for this simple task, causing a tiny degradation due to overfitting, while the lightweight **GRU** has lower capacity, yielding a raw MAE of 16.1691.
- **Calibration Impact**: BiLSTM performs best under the **Strict Monotonic Wear Constraint** (MAE = 45.1713), indicating that its bidirectional sequential context helps preserve a smooth, physically-consistent wear profile over time.

---

### 4.2.2 Dataset FD002 (6 Operating Conditions, 1 Fault Mode)
The test set consists of 253 engines, producing 26,505 sequence windows. The results for FD002 are as follows:

| Model | Parameters | Inference Time (ms) | Raw MAE | Raw RMSE | Physics MAE (Monotonic) | Physics RMSE (Monotonic) | Physics MAE (Strict) | Physics RMSE (Strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-LSTM** | 29,281 | 14.92 | **22.1740** | **31.6914** | 25.9409 | 37.0980 | 53.7267 | 66.0714 |
| **BiLSTM** | 66,337 | 30.84 | 22.6032 | 31.8289 | **24.2743** | **34.1049** | 53.8118 | 66.2803 |
| **LSTM** | 22,849 | 18.71 | 23.0781 | 32.4892 | 24.9939 | 34.8499 | **53.5169** | **66.0612** |
| **GRU** | 17,345 | 20.68 | 23.1555 | 32.3807 | 24.9084 | 34.6660 | 53.8009 | 66.2661 |
| **Hybrid Attention** | 62,449 | 31.71 | 23.3230 | 32.6282 | 27.2074 | 37.9929 | 54.7473 | 67.6517 |

#### Best Model and Rationale:
- **Best Model**: **CNN-LSTM (Spatial-Temporal Hybrid)** (Raw MAE = 22.1740).
- **Why**: FD002 has 6 operating conditions, meaning the engines operate across different regimes (altitudes, speeds, throttle settings). These operating condition variations introduce high-frequency fluctuations in sensor readings. The Conv1D feature extraction layer in **CNN-LSTM** filters out this spatial/sensor-level noise before passing the features to the temporal sequence layers (LSTM), resulting in the lowest MAE.
- **Inference Speed**: CNN-LSTM also provides the fastest inference speed (14.92 ms per engine), making it highly suitable for real-time edge processing under complex operating conditions.

---

### 4.2.3 Dataset FD003 (1 Operating Condition, 2 Fault Modes)
The test set consists of 100 engines, producing 13,696 sequence windows. The results for FD003 are as follows:

| Model | Parameters | Inference Time (ms) | Raw MAE | Raw RMSE | Physics MAE (Monotonic) | Physics RMSE (Monotonic) | Physics MAE (Strict) | Physics RMSE (Strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid Attention** | 62,449 | 35.97 | **11.1049** | 15.9738 | **11.8052** | 17.4454 | **50.2284** | **60.7166** |
| **CNN-LSTM** | 29,281 | 20.03 | 11.4361 | **14.8645** | 12.5661 | **16.9493** | 50.7612 | 60.9924 |
| **BiLSTM** | 66,337 | 39.88 | 11.9651 | 16.1285 | 12.9437 | 17.8307 | 52.1939 | 62.2350 |
| **GRU** | 17,345 | 24.53 | 11.9877 | 16.6919 | 12.8208 | 18.5562 | 51.9613 | 62.0987 |
| **LSTM** | 22,849 | 27.09 | 12.2926 | 16.5193 | 13.0892 | 18.0156 | 51.6228 | 61.8990 |

#### Best Model and Rationale:
- **Best Model**: **Hybrid Attention Model (CNN-BiLSTM-GRU-Attention)** (Raw MAE = 11.1049).
- **Why**: FD003 features a single operating condition but introduces an additional fault mode (High-Pressure Compressor Inlet and Fan degradation). Multi-fault datasets have complex, non-linear degradation paths depending on which component is failing. The Multi-Head Attention layer in the **Hybrid Attention** model dynamically weights the relevant sensors for each specific fault mode, leading to the lowest MAE.
- **Calibration**: Hybrid Attention also achieves the best Monotonic (11.8052) and Strict Monotonic (50.2284) MAE, confirming its robustness in tracking irreversible wear.

---

### 4.2.4 Dataset FD004 (6 Operating Conditions, 2 Fault Modes)
The test set consists of 237 engines, producing 34,081 sequence windows. The results for FD004 are as follows:

| Model | Parameters | Inference Time (ms) | Raw MAE | Raw RMSE | Physics MAE (Monotonic) | Physics RMSE (Monotonic) | Physics MAE (Strict) | Physics RMSE (Strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-LSTM** | 29,281 | 31.00 | **22.7792** | 30.4693 | 25.3534 | 35.2611 | 65.2917 | 79.3276 |
| **BiLSTM** | 66,337 | 87.19 | 23.0103 | **30.3346** | **24.7641** | **34.0127** | **63.1175** | **77.2281** |
| **Hybrid Attention** | 62,449 | 62.92 | 24.0148 | 31.7232 | 26.9569 | 36.7887 | 64.9795 | 79.0888 |
| **LSTM** | 22,849 | 19.40 | 27.0456 | 35.3813 | 28.5130 | 37.4879 | 65.8392 | 79.8002 |
| **GRU** | 17,345 | 25.11 | 27.5192 | 35.8441 | 28.8030 | 38.0314 | 65.2452 | 79.2700 |

#### Best Model and Rationale:
- **Best Model**: **CNN-LSTM (Spatial-Temporal Hybrid)** (Raw MAE = 22.7792) closely followed by **BiLSTM** (Raw MAE = 23.0103).
- **Why**: FD004 is the most complex dataset in the NASA C-MAPSS benchmarks. It combines 6 operating conditions (high spatial sensor noise) and 2 fault modes (non-linear degradation pathways). The Conv1D layer of **CNN-LSTM** removes high-frequency operational regime noise, and the subsequent LSTM layers model the temporal sequences.
- **Calibration**: BiLSTM provides the best Monotonic MAE (24.7641) and Strict Monotonic MAE (63.1175) because the bidirectional temporal recurrence is better suited to maintaining smooth degradation trajectories across operating conditions.

---

# Part 5: Detailed Dataset Analysis (FD001–FD004)

This section provides a detailed breakdown of the four sub-datasets in the NASA C-MAPSS benchmark. It explains why operating conditions increase RUL estimation difficulty more than fault modes.

---

## 5.1 C-MAPSS Sub-Dataset Reference Sheet

| Dataset | Operating Conditions | Fault Modes | Sensors Monitored | Train Engines | Test Engines |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FD001** | 1 (Sea Level) | 1 (HPC Inlet) | 21 | 100 | 100 |
| **FD002** | 6 (Complex) | 1 (HPC Inlet) | 21 | 260 | 259 |
| **FD003** | 1 (Sea Level) | 2 (HPC, Fan) | 21 | 100 | 100 |
| **FD004** | 6 (Complex) | 2 (HPC, Fan) | 21 | 249 | 248 |

---

## 5.2 Operating Condition Complexity vs. Fault Mode Complexity
Analysis of our experimental results reveals a fundamental characteristic of turbofan engine RUL prediction: **operating condition complexity degrades performance much more severely than fault mode complexity.**

```
FD001 (1 Op, 1 Fault) ────> MAE = 11.2679
                                 │
                 (Add Fault Mode)│(+9% Error Increase)
                                 ▼
FD003 (1 Op, 2 Faults) ───> MAE = 12.2926
```
```
FD001 (1 Op, 1 Fault) ────> MAE = 11.2679
                                 │
            (Add Op Conditions)  │(+104% Error Increase)
                                 ▼
FD002 (6 Op, 1 Fault) ────> MAE = 23.0782
```

### 5.2.1 The Impact of Fault Modes
Introducing an additional fault mode (moving from FD001 to FD003) increases the baseline LSTM MAE from **11.2679** to **12.2926** (a **9.0%** increase in error). 
- While the model must now learn two different wear patterns (HPC Inlet wear vs. Fan Inlet wear), the sensors are recorded at a constant sea-level operational regime. 
- The degradation curves remain relatively smooth, and the signals are clean, which allows the temporal layers to learn the failure trends easily.

### 5.2.2 The Impact of Operating Conditions
In contrast, introducing six operating conditions (moving from FD001 to FD002) increases the MAE from **11.2679** to **23.0782** (a **104.8%** increase in error, more than doubling).
- In FD002, the engines operate across six combinations of altitude, mach number, and throttle setting.
- This variation causes sensor readings to shift abruptly as flight conditions change, introducing significant noise and fluctuations.
- The model must filter out these flight-state variations to identify the underlying engine wear trend.
- This operational variability is why spatial-filtering layers like the Conv1D in **CNN-LSTM** are necessary to achieve optimal performance on complex datasets like FD002 and FD004.
