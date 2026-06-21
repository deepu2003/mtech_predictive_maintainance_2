# Explainable and Uncertainty-Aware Predictive Maintenance Decision Support Framework for Aircraft Engine Remaining Useful Life (RUL) Prediction

---

## SECTION 1: PROJECT OVERVIEW

### 1.1 Project Title
**Explainable and Uncertainty-Aware Predictive Maintenance Decision Support Framework for Aircraft Engine Remaining Useful Life (RUL) Prediction using NASA C-MAPSS Dataset**

### 1.2 Problem Statement
In high-stakes industrial environments such as aviation, predicting when a system will fail is critical to preventing catastrophic outcomes, minimizing downtime, and optimizing resource allocation. Conventional Deep Learning (DL) models for Remaining Useful Life (RUL) estimation operate as "black boxes." They output a single deterministic RUL point prediction without quantifying the model's confidence (uncertainty) or explaining which sensor inputs drove the prediction. 

This lack of transparency and reliability represents a major barrier to the adoption of DL-based predictive maintenance systems. Operators cannot verify if a prediction is based on physical engine degradation or sensor noise, nor can they gauge the risk of acting on a false alarm. Consequently, a framework is needed that integrates RUL prediction, uncertainty quantification, explainability, composite risk scoring, and rule-based decision support.

```
+---------------------------+     +-------------------------------+
| Traditional Deep Learning | --> | Point RUL Prediction          | (No Uncertainty, No Explainability)
+---------------------------+     +-------------------------------+
                                                  |
                                                  v
+---------------------------+     +-------------------------------+
| Proposed Framework        | --> | Explainable, Uncertainty-Aware| (SHAP + MC Dropout + Risk Scoring)
+---------------------------+     +-------------------------------+
```

### 1.3 Project Objectives
1. **Multi-Model Implementation**: Design, train, and compare diverse deep learning architectures (LSTM, GRU, BiLSTM, CNN-LSTM, and a SOTA CNN-LSTM-GRU Hybrid with Attention) to model turbofan engine degradation.
2. **Uncertainty Quantification**: Utilize Monte Carlo (MC) Dropout to estimate the epistemic uncertainty of RUL predictions, providing confidence bounds for decision-makers.
3. **Explainability**: Integrate SHAP (SHapley Additive exPlanations) to dynamically identify which sensors contribute most to the predicted degradation state, ensuring transparency.
4. **Risk Scoring & Decision Support**: Build a composite risk engine combining RUL proximity and normalized uncertainty, feeding into a rule-based reasoning layer that generates natural language rationales and recommendations.
5. **Interactive Dashboard**: Construct an interactive Streamlit decision-support dashboard to visualize predictions, explainability metrics, uncertainty bounds, and recommendations across datasets.

### 1.4 Industrial Significance of Predictive Maintenance
Predictive Maintenance (PdM) transforms maintenance strategies from reactive (fixing after failure) or preventative (fixing on a rigid schedule) to proactive (servicing based on actual machine health). By predicting when an asset will fail:
- **Safety is enhanced**: Catastrophic in-flight failures of turbofan engines are avoided.
- **Costs are reduced**: Preventative maintenance schedule margins can be safely extended, reducing parts replacement costs.
- **Downtime is minimized**: Maintenance windows and inventory parts can be planned around operational schedules.

### 1.5 Remaining Useful Life (RUL) and the NASA C-MAPSS Dataset
Remaining Useful Life (RUL) represents the remaining operational cycles of an engine before it reaches its failure threshold. To evaluate PdM systems, NASA developed the **Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset. It simulates realistic turbofan engine degradation patterns under complex operating conditions, structured into four sub-datasets:

| Dataset | Operating Conditions | Fault Modes | Train Engines | Test Engines |
| :--- | :---: | :---: | :---: | :---: |
| **FD001** | 1 (Sea Level) | 1 (HPC Inlet) | 100 | 100 |
| **FD002** | 6 | 1 (HPC Inlet) | 260 | 259 |
| **FD003** | 1 (Sea Level) | 2 (HPC Inlet, Fan) | 100 | 100 |
| **FD004** | 6 | 2 (HPC Inlet, Fan) | 249 | 248 |

---

## SECTION 2: COMPLETE PROJECT ARCHITECTURE

The framework represents a multi-tiered pipeline that converts raw high-frequency sensor readings into actionable maintenance decisions. The architecture flows as follows:

```
[Raw Sensor Data]
       ↓
[Data Preprocessing] ──> (MinMaxScaler fitted on Train, Piecewise RUL Clipping)
       ↓
[Feature Engineering] ──> (24 Feature Columns selected)
       ↓
[Window Generation] ──> (30-Cycle Sliding Time Windows)
       ↓
[Model Inference] ──> (LSTM, GRU, BiLSTM, CNN-LSTM, CNN-LSTM-GRU with Attention)
       ↓
[Uncertainty Quantification] ──> (100 MC Dropout Passes -> Mean & Std Dev RUL)
       ↓
[Explainability Engine] ──> (SHAP GradientExplainer on Background Data)
       ↓
[Composite Risk Assessment] ──> (Failure Proximity * [1 + Normalized Uncertainty])
       ↓
[Reasoning Layer] ──> (Rule-Based Priority & Natural Language Rationale)
       ↓
[Decision Support Dashboard] ──> (Interactive UI with Model Selector)
```

### 2.1 Stages of the Pipeline
1. **Raw Sensor Data**: Inputs consist of operational setting settings and sensor channels from turbofan engines.
2. **Preprocessing**: Cleans data and caps the maximum RUL target variable (usually at 125 cycles) to model a piecewise linear degradation trajectory.
3. **Feature Scaling**: Applies MinMaxScaler to sensor values. The scaler is fitted exclusively on training data to prevent leakage.
4. **Window Generation**: Creates temporal sequence windows (30 cycles back) to capture temporal history.
5. **Model Inference**: Models generate predictions. Early stopping and checkpoints protect model training.
6. **Uncertainty Quantification**: Enabling Dropout at test time (MC Dropout) produces 100 variations of prediction, estimating variance.
7. **Explainability (SHAP)**: Explains sensor feature contributions dynamically.
8. **Risk Assessment**: Combines failure proximity and prediction uncertainty into a composite risk index.
9. **Reasoning Layer**: Evaluates risk levels and assigns maintenance actions.
10. **Dashboard**: Streamlit UI serves as the front-end for users.

---

## SECTION 3: PROJECT FOLDER STRUCTURE

The workspace is organized into modular directories reflecting research, framework, and presentation boundaries:

```
Mtech_Predictive_Maintainance/
├── config/                 # Configurations for dataset file paths and models
├── dashboard/              # Streamlit dashboard pages, app, and data loaders
│   ├── pages/              # Individual sub-views of the user interface
│   └── utils/              # Loading utilities for CSVs and plots
├── data/                   # Dataset files
│   └── raw/                # Original NASA C-MAPSS text files
├── docs/                   # Academic thesis, audit, and architecture docs
├── evaluation/             # Model evaluation, SHAP, and uncertainty scripts
├── framework/              # Main Predictor class, metrics, risk, recommendations
├── models/                 # Model builders and multi-model training scripts
├── preprocessing/          # C-MAPSS data loaders
├── reasoning/              # Decision rules engine and runners
├── results/                # Output directory containing predictions and comparisons
└── saved_models/           # Saved Keras model files (.keras format)
```

### 3.1 Interaction Map

```
                     +---------------------------------------+
                     |         data/raw/ (NASA Text)         |
                     +---------------------------------------+
                                         │
                                         ▼
                     +---------------------------------------+
                     |         preprocessing/load_data.py    |
                     +---------------------------------------+
                                         │
                                         ▼
                     +---------------------------------------+
                     |            models/                    |
                     |  (train_all_models.py -> saved_models)|
                     +---------------------------------------+
                                         │
                                         ▼
                     +---------------------------------------+
                     |          evaluation/                  |
                     |  (uncertainty_eval.py / explain_shap) |
                     +---------------------------------------+
                                         │
                                         ▼
                     +---------------------------------------+
                     |          reasoning/                   |
                     |  (run_reasoning.py -> results/*.csv)  |
                     +---------------------------------------+
                                         │
                                         ▼
                     +---------------------------------------+
                     |          dashboard/                   |
                     |  (app.py UI loads results and plots)  |
                     +---------------------------------------+
```

---

## SECTION 4: FILE-BY-FILE EXPLANATION

### 4.1 `run_experiments.py`
- **Purpose**: Unified automation coordinator that runs model training, evaluation, uncertainty, SHAP, and reasoning scripts in order.
- **Workflow**: Iterates over all datasets and models, runs training commands, runs `uncertainty_eval.py`, runs `explain_shap.py`, runs `compare_all_models.py`, and executes `run_reasoning.py`.
- **Inputs**: CLI flags `--epochs` (int), `--dataset` (str), `--model` (str).
- **Outputs**: Fully trained model checkpoints, generated results folders, CSV files, and comparison Markdown reports.
- **Interactions**: Executes all command-line runners of the project.

### 4.2 `run_pipeline.py`
- **Purpose**: Main console entry point to summarize precomputed results of the framework.
- **Inputs**: Dataset argument (e.g., `FD001`).
- **Outputs**: Prints summary details of frozen results, metrics, uncertainty, and recommendations to standard output.
- **Interactions**: Instantiates engines from the `framework/` package.

### 4.3 `preprocessing/load_data.py`
- **Purpose**: Parsing and formatting raw NASA text files.
- **Inputs**: Train, test, and ground truth RUL text file paths.
- **Outputs**: Three pandas DataFrames: `train_df`, `test_df`, `rul_df` with standard sensor column headers.

### 4.4 `models/lstm_baseline.py`
- **Purpose**: Builds the standard baseline LSTM network.
- **Functions**: `build_lstm_model(input_shape)` returns a Keras sequential model.

### 4.5 `models/gru_model.py`
- **Purpose**: Builds the lightweight GRU network.
- **Functions**: `build_gru_model(input_shape)` returns a sequential model with GRU and Dropout layers.

### 4.6 `models/bilstm_model.py`
- **Purpose**: Builds the Bidirectional LSTM model with MultiHead Attention.
- **Functions**: `build_bilstm_attention_model(input_shape)` returning a functional Keras model.

### 4.7 `models/cnn_lstm.py`
- **Purpose**: Builds the Conv1D + LSTM hybrid model.
- **Functions**: `build_cnn_lstm_model(input_shape)` returns a model combining spatial feature extraction and sequential modeling.

### 4.8 `models/hybrid_attention_model.py`
- **Purpose**: Builds the state-of-the-art CNN-BiLSTM-GRU-Attention model.
- **Functions**: `build_hybrid_attention_model(input_shape)` returning a complex Keras functional model.

### 4.9 `models/train_all_models.py`
- **Purpose**: Core script to train any model configuration with engine-level validation splits.
- **Inputs**: Dataset, model name, epochs, batch size.
- **Outputs**: Serialized `.keras` files inside `saved_models/`.

### 4.10 `evaluation/compare_all_models.py`
- **Purpose**: Computes raw and physics-calibrated predictions to print a comparison Markdown report.
- **Inputs**: Target dataset name.
- **Outputs**: Saves `model_comparison_v2.md` inside `results/{dataset}/`.

### 4.11 `evaluation/uncertainty_eval.py`
- **Purpose**: Performs Monte Carlo Dropout simulation to calculate prediction variances, risk scores, and error correlations.
- **Inputs**: Dataset name, model name.
- **Outputs**: `uncertainty_results_{model}.csv` and `metrics/final_metrics_{model}.csv`.

### 4.12 `evaluation/explain_shap.py`
- **Purpose**: Calculates SHAP feature importances using Keras GradientExplainer.
- **Inputs**: Dataset name, model name.
- **Outputs**: SHAP values saved to `feature_importance_{model}.csv`, bar plots, and summary scatter plots.

### 4.13 `reasoning/reasoning_engine.py`
- **Purpose**: Underlying rules mapping numeric predictions and uncertainty to semantic labels.
- **Functions**: `get_decision_confidence()`, `get_priority()`, `generate_reasoning_trace()`, `generate_decision_rationale()`.

### 4.14 `reasoning/run_reasoning.py`
- **Purpose**: Iterates over all datasets and models to apply the reasoning rules and save annotated data.
- **Inputs**: Selected model name or `all`.
- **Outputs**: Generates `reasoning_results_{model}.csv` containing natural language rationale traces.

### 4.15 `dashboard/utils/data_loader.py`
- **Purpose**: Centralized safe CSV reader providing model-specific data load pathways.
- **Outputs**: Returns DataFrames for dashboard components.

---

## SECTION 5: DATA PREPROCESSING PIPELINE

Turbofan engine data consists of multiple time-series trajectories. The preprocessing pipeline transforms this data into sequences ready for deep learning training.

```
Raw Text Data (Space-separated)
      │
      ▼
[Parse Columns] ──> engine_id, cycle, op_settings (1-3), sensors (1-21)
      │
      ▼
[Generate RUL] ──> RUL = max_cycle - current_cycle
      │
      ▼
[Clip RUL] ──> RUL = min(RUL, 125) (Piecewise Degradation Model)
      │
      ▼
[Scaling] ──> MinMaxScaler fitted on Train Features only
      │
      ▼
[Engine Split] ──> 80% Train Engines / 20% Val Engines (No overlap!)
      │
      ▼
[Sliding Window] ──> Extract windows of size 30: [t-29, t-28, ..., t]
```

### 5.1 RUL Target Generation and Piecewise Linear Formulation
For a healthy engine, wear accumulates slowly during the early cycles of operation. A model attempting to predict RUL during this period will introduce noise. To reflect this, we apply a piecewise linear model: RUL decreases linearly only after the engine begins to degrade. This threshold is set at **125 cycles**:
$$\text{Target RUL} = \min(125, \text{Max Cycle} - \text{Current Cycle})$$

### 5.2 Leakage Prevention and Engine-Level Splitting
In predictive maintenance, random train/test splits lead to **data leakage** because cycles from the same engine appear in both splits. To prevent this, we perform an **engine-level split**:
1. Retrieve unique engine IDs (e.g., 100 engines in FD001).
2. Split engine IDs (80% for training, 20% for validation).
3. Extract cycles corresponding to those engines to build sequence windows.
4. Scale inputs using a `MinMaxScaler` fitted **only** on the training engines.

---

## SECTION 6: MODEL ARCHITECTURES

### 6.1 LSTM (Long Short-Term Memory)
- **Architecture**: Contains LSTM layers that process input sequences, followed by a Dropout layer and a Dense output layer.
- **Input Shape**: `(30, 24)` (30 cycles, 24 normalized features).
- **Output Shape**: `(1,)` (Predicted RUL).
- **Pros**: Good at capturing temporal dependencies.
- **Cons**: Slow sequential processing.

```
Input (30, 24) ──> [LSTM (64)] ──> [Dropout (0.2)] ──> [Dense (1)] ──> Output RUL
```

### 6.2 GRU (Gated Recurrent Unit)
- **Architecture**: A simplified version of LSTM with update and reset gates.
- **Pros**: Fewer parameters, fast inference, lower memory footprint.
- **Cons**: Slightly lower representation capacity on complex datasets.

```
Input (30, 24) ──> [GRU (64)] ──> [Dropout (0.2)] ──> [Dense (1)] ──> Output RUL
```

### 6.3 BiLSTM (Bidirectional LSTM)
- **Architecture**: Processes the sequence in both forward and backward directions, combining context from both ends.
- **Pros**: Captures past and future temporal context.
- **Cons**: Computationally expensive.

```
                     ┌──> [LSTM Forward]  ──┐
Input (30, 24) ──> ──┤                      ├──> [Attention] ──> [Dense (1)] ──> Output
                     └──> [LSTM Backward] ──┘
```

### 6.4 CNN-LSTM
- **Architecture**: Conv1D layers extract features across sensor channels first, followed by MaxPooling, and then an LSTM layer processes the sequence.
- **Pros**: Reduces temporal dimensionality and extracts local patterns.
- **Cons**: May lose fine-grained temporal resolution.

```
Input (30, 24) ──> [Conv1D (32)] ──> [MaxPooling] ──> [LSTM (64)] ──> [Dense (1)] ──> Output
```

### 6.5 SOTA Hybrid (CNN-LSTM-GRU with Attention)
- **Architecture**: Combines Conv1D feature extraction, a Bidirectional LSTM layer, a GRU layer, Multi-Head Attention, residual additions, and Layer Normalization.
- **Pros**: High accuracy; combines spatial feature extraction, bidirectional modeling, and attention weighting.
- **Cons**: High parameter count and training latency.

```
Input ──> [Conv1D] ──> [MaxPool] ──> [BiLSTM] ──> [GRU] ──> [Multi-Head Attention] ──> [Add] ──> [LayerNorm] ──> Output
```

---

## SECTION 7: TRAINING WORKFLOW

The training configuration follows these parameters:
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Mean Squared Error (MSE)
- **Epochs**: 15 (max 20)
- **Batch Size**: 32
- **Callbacks**:
  - `EarlyStopping`: Monitor validation Mean Absolute Error (`val_mae`) with a patience of 4 epochs.
  - `ModelCheckpoint`: Save only the model file that achieves the lowest validation MAE.

When training begins, dataset sequences are loaded into memory and shuffled. In each epoch, the model processes batches, computes gradients, updates weights, and evaluates validation performance. If validation performance does not improve for 4 consecutive epochs, training terminates to prevent overfitting.

---

## SECTION 8: EVALUATION PIPELINE

Model performance is evaluated using raw and calibrated metrics:

### 8.1 Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE)
- **MAE** measures average prediction error magnitude:
$$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |y_i - \hat{y}_i|$$
- **RMSE** penalizes larger errors more heavily:
$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$

### 8.2 Physics-Informed Monotonicity Constraints
Physical wear accumulates irreversibly over time. RUL predictions should logically never increase. To enforce this, we apply two post-processing calibrations:

#### 1. Monotonic Wear Constraint
Forces the prediction at cycle $t$ to be less than or equal to the prediction at cycle $t-1$:
$$\hat{y}_t^{\text{monotonic}} = \min_{1 \le i \le t} \hat{y}_i$$

#### 2. Strict Monotonic Wear Constraint
Enforces that RUL must decrease by at least 1 cycle for each cycle of operation:
$$\hat{y}_t^{\text{strict}} = \min(\hat{y}_{t-1}^{\text{strict}} - 1, \hat{y}_t)$$

---

## SECTION 9: OUTPUT ANALYSIS USING EXPERIMENTAL RESULTS

Reviewing the logs from our automated execution runs shows the behavior of the training pipeline:

### 9.1 Model Compile and Checkpoint Saving
When `train_all_models.py` runs, we observe:
```
=========================================
Training BILSTM on Dataset FD001
=========================================
Training samples  : 16512
Validation samples: 4119
Input Shape       : (30, 24)
LSTM Architecture
Model: "functional_1"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
================================================================_
 input_1 (InputLayer)        (None, 30, 24)            0         
 bidirectional (Bidirectiona  (None, 30, 128)           45568     
 l)                                                              
 multi_head_attention (Multi  (None, 30, 128)           33408     
 HeadAttention)                                                  
 dropout (Dropout)           (None, 30, 128)           0         
 global_average_pooling1d (G  (None, 128)              0         
 lobalAveragePooling1D)                                          
 dense (Dense)               (None, 32)                4128      
 dropout_1 (Dropout)         (None, 32)                0         
 dense_1 (Dense)             (None, 1)                 33        
================================================================_
Total params: 83,137 (324.75 KB)
```
As epochs advance, `ModelCheckpoint` saves the best weights:
```
Epoch 1/5
516/516 [==============================] - 22s 37ms/step - loss: 1422.3512 - mae: 28.1205 - val_loss: 432.1283 - val_mae: 16.4820
Epoch 1: val_mae improved from inf to 16.48201, saving model to saved_models/FD001_bilstm_best.keras
```

---

## SECTION 10: MODEL COMPARISON RESULTS

Based on the generated outputs, we compile and analyze the cross-model metrics:

### 10.1 Dataset FD001 (Simple: 1 Operating Condition, 1 Fault Mode)
- **Best Model**: LSTM (Raw MAE = 11.2679) / BiLSTM (Raw MAE = 11.3652).
- **Worst Model**: GRU (Raw MAE = 16.1691).
- **Interpretation**: On simpler datasets, baseline recurrent architectures capture degradation patterns effectively. The lightweight GRU trades off representation capacity, resulting in a higher error.

### 10.2 Dataset FD002 (Complex: 6 Operating Conditions, 1 Fault Mode)
- **Best Model**: CNN-LSTM (Raw MAE = 22.1740) / BiLSTM (Raw MAE = 22.6032).
- **Worst Model**: Hybrid Attention (Raw MAE = 23.3230).
- **Interpretation**: Operating-condition variability introduces spatial sensor noise. The Conv1D feature extraction in CNN-LSTM filters out high-frequency fluctuations before passing data to the temporal layers, improving robustness.

### 10.3 Dataset FD003 (Moderate: 1 Operating Condition, 2 Fault Modes)
- **Best Model**: Hybrid Attention (Raw MAE = 11.1049).
- **Worst Model**: LSTM (Raw MAE = 12.2926).
- **Interpretation**: Multi-fault datasets feature complex degradation paths. The Multi-Head Attention layer dynamically weights different sensors, helping the Hybrid Attention model identify which components are failing.

### 10.4 Dataset FD004 (High Complexity: 6 Operating Conditions, 2 Fault Modes)
- **Best Model**: CNN-LSTM (Raw MAE = 22.7792) / BiLSTM (Raw MAE = 23.0103).
- **Worst Model**: GRU (Raw MAE = 27.5192).
- **Interpretation**: Combining multiple faults and six operating conditions degrades performance for all models. CNN-LSTM and BiLSTM handle the complexity best, while GRU shows higher errors.

---

## SECTION 11: UNCERTAINTY QUANTIFICATION

### 11.1 Epistemic Uncertainty and MC Dropout
Deep learning models are prone to making overconfident, incorrect predictions when exposed to noisy or out-of-distribution inputs. To prevent this, we quantify **epistemic uncertainty** using **Monte Carlo (MC) Dropout**:
1. Keep Dropout layers active during inference (`training=True`).
2. Run $T = 100$ stochastic forward passes.
3. Compute the mean prediction ($\mu$) and standard deviation ($\sigma$):
$$\mu = \frac{1}{T}\sum_{t=1}^{T} \hat{y}^{(t)}, \quad \sigma = \sqrt{\frac{1}{T}\sum_{t=1}^{T} (\hat{y}^{(t)} - \mu)^2}$$

The standard deviation ($\sigma$) measures prediction uncertainty. A low standard deviation indicates high model confidence, while a high standard deviation signals caution.

```
       MC Dropout Passes (T=100)
┌─────┬─────┬─────┬─────┬───────────┐
│Pass1│Pass2│Pass3│ ... │  Pass100  │
└─────┴─────┴─────┴─────┴───────────┘
   │     │     │             │
   └─────┴─────┼─────────────┘
               ▼
       [Mean & Std Dev] ──> Mean RUL (Prediction) & Std Dev (Uncertainty)
```

---

## SECTION 12: SHAP EXPLAINABILITY

### 12.1 Dynamic Sensor Contributions
We use SHAP (SHapley Additive exPlanations) to explain which sensor readings drive the RUL predictions. This additive feature attribution method calculates Shapley values for each sensor over the 30-cycle sliding window.

For example, on dataset FD001:
- Sensor 11 (HPC Outlet Temperature) and Sensor 4 (LPT Outlet Temperature) consistently show high SHAP importances.
- This indicates that high temperatures at the HPC and LPT outlets are strong indicators of engine wear, which aligns with thermodynamic degradation principles.

```
Sensor 11 (HPC Temp)  ■■■■■■■■■■■■■■■■■■■■ [0.45 SHAP Value]
Sensor 4 (LPT Temp)   ■■■■■■■■■■■■ [0.28 SHAP Value]
Sensor 9 (Thrust)     ■■■■ [0.09 SHAP Value]
```

---

## SECTION 13: REASONING ENGINE

The reasoning layer maps numeric predictions and uncertainties to actionable semantic labels and decisions.

### 13.1 Composite Risk Score
The risk score incorporates both the proximity to failure and the prediction uncertainty:
$$\text{Failure Proximity} = 1 - \frac{\text{Predicted RUL}}{\max(\text{Predicted RUL})}$$
$$\text{Normalized Uncertainty} = \frac{\text{Uncertainty}}{\max(\text{Uncertainty})}$$
$$\text{Risk Score} = \text{Failure Proximity} \times (1 + \text{Normalized Uncertainty})$$
This score is normalized to $[0, 1]$ and categorized into Low, Medium, and High risk levels.

### 13.2 Decision Confidence and Maintenance Priority
We determine the priority level by combining the risk category and model confidence:

| Risk Category | Model Confidence | Maintenance Priority | Maintenance Action |
| :--- | :--- | :--- | :--- |
| **High** | High (Low Uncertainty) | **CRITICAL** | Immediate maintenance action required |
| **High** | Medium / Low | **HIGH** | Schedule immediate inspection |
| **Medium** | Any | **MEDIUM** | Schedule preventive inspection |
| **Low** | Any | **LOW** | Continue routine monitoring |

```
                       Uncertainty Level
                  Low         Medium        High
             ┌────────────┬────────────┬────────────┐
      High   │  CRITICAL  │    HIGH    │    HIGH    │
Risk         ├────────────┼────────────┼────────────┤
Level Medium │   MEDIUM   │   MEDIUM   │   MEDIUM   │
             ├────────────┼────────────┼────────────┤
      Low    │    LOW     │    LOW     │    LOW     │
             └────────────┴────────────┴────────────┘
```

---

## SECTION 14: DASHBOARD EXPLANATION

The Streamlit dashboard (`dashboard/app.py`) serves as the front-end for users. It contains the following modules:

1. **Sidebar Controls**: Dropdowns allow users to select the dataset (FD001–FD004) and the model (LSTM, GRU, BiLSTM, CNN-LSTM, Hybrid Attention).
2. **Overview Page**: Displays high-level KPIs, including average RUL, average uncertainty, risk category distributions, and a list of high-priority engines.
3. **Risk Assessment Page**: Visualizes risk score distributions and correlates risk against RUL predictions.
4. **Reasoning Layer Page**: Displays priority matrices, semantic rationales, and traces for decision-makers.
5. **Recommendations Page**: Provides actionable recommendations (e.g., "Schedule preventive inspection") based on the priority matrix.
6. **Uncertainty Analysis Page**: Plots uncertainty histograms, confidence donuts, and scatter charts of uncertainty vs. RUL.
7. **Explainability Page**: Renders dynamic SHAP feature importance bar charts and Completed Feature rankings.
8. **Model Comparison Page**: Displays a comparison table from `model_comparison_v2.md` comparing model architectures, parameter counts, inference speeds, and raw vs. calibrated errors.

---

## SECTION 15: COMPLETE EXECUTION FLOW

### 15.1 Running `python run_experiments.py`
1. The script parses input arguments.
2. It sets the `PYTHONPATH` environment variable.
3. It calls `train_all_models.py` to train the models and save checkpoints.
4. It calls `uncertainty_eval.py` to run 100 MC Dropout passes and compute risk metrics.
5. It runs `explain_shap.py` to compute SHAP values and save plots.
6. It runs `compare_all_models.py` to generate the comparison Markdown report.
7. It runs `run_reasoning.py` to generate reasoning traces for the dashboard.

### 15.2 Running `python -m evaluation.compare_all_models FD001`
1. Loads test sequences.
2. Loads checkpoints for all models.
3. Computes raw predictions.
4. Applies physics-informed calibrations.
5. Tabulates MAE, RMSE, parameter counts, and inference speeds.
6. Saves the results to `model_comparison_v2.md`.

---

## SECTION 16: GENERATED OUTPUT FILES

- **`saved_models/{dataset}_{model}_final.keras`**: Serialized model architecture and weights.
- **`results/{dataset}/uncertainty_results_{model}.csv`**: Records true RUL, predicted RUL, uncertainty standard deviation, and computed risk scores.
- **`results/{dataset}/metrics/final_metrics_{model}.csv`**: Summarizes error and correlation metrics.
- **`results/{dataset}/shap/feature_importance_{model}.csv`**: Stores average SHAP attributions for each sensor.
- **`results/reasoning_results_{model}.csv`**: Contains annotated RUL, risk levels, and natural language rationales.
- **`results/{dataset}/model_comparison_v2.md`**: Markdown report detailing cross-model performance.

---

## SECTION 17: RESEARCH CONTRIBUTIONS

1. **Model-Agnostic Design**: The framework decouples the model architecture from the evaluation, explainability, and risk estimation layers, making it compatible with any sequential model.
2. **Epistemic Uncertainty Quantification**: Epistemic uncertainty is quantified using MC Dropout. High standard deviations flag unreliable predictions.
3. **SHAP Integration**: Attic attributions explain the features driving degradation predictions, enhancing transparency.
4. **Physically-Consistent Wear Constraints**: Post-processing calibrations enforce that predicted RUL does not increase, aligning with irreversible wear physics.
5. **Actionable Decision Support**: The reasoning layer translates complex outputs into clear, natural language recommendations.

---

## SECTION 18: FUTURE ENHANCEMENTS

1. **Transformer Architectures**: Integrating models like Vision Transformers (ViT) or PatchTST to capture long-range dependencies.
2. **Digital Twin Integration**: Running models alongside physical asset simulations to update parameters dynamically.
3. **Edge Deployment**: Using quantization to deploy lightweight models (like GRUs) directly on sensor nodes.
4. **Reinforcement Learning**: Optimizing maintenance schedules by treating decision-making as a Markov Decision Process (MDP).
5. **Online Learning**: Updating models continuously as new stream data becomes available.

---

## SECTION 19: CONCLUSION

This project implements an explainable and uncertainty-aware predictive maintenance decision support framework using the NASA C-MAPSS dataset. By evaluating diverse models (LSTM, GRU, BiLSTM, CNN-LSTM, and a SOTA Hybrid Attention Model), we establish a comprehensive baseline for RUL prediction. 

Integrating Monte Carlo Dropout and SHAP explainability provides the transparency needed for high-stakes decisions. The composite risk engine and reasoning layer translate numeric predictions into semantic priority levels and actionable recommendations. The interactive Streamlit dashboard provides a user-friendly interface for operators, helping bridge the gap between complex deep learning models and industrial maintenance workflows.
