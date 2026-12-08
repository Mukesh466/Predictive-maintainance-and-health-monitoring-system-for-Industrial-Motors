# Industrial Machine Predictive Maintenance — LSTM + Streamlit

## What this project does
1. Upload a timestamped industrial machine CSV.
2. Clean blank rows, duplicate records, timestamp and numeric fields, and missing sensor values.
3. Download the cleaned CSV.
4. Train an LSTM model to predict `rul_hours` from historical sensor sequences.
5. Evaluate with MAE, RMSE and R².
6. View sensor trends, training loss, actual-vs-predicted RUL and machine-wise predictions.

## Important dataset requirement
Supervised RUL training requires a genuine `rul_hours` target column. The selected-columns CSV that contains only sensor fields cannot train an RUL model. Do not invent or fill target labels. The complete Kaggle file described by the dataset documentation should contain `rul_hours`.

Required sensor columns:
- `timestamp`, `machine_id`
- `vibration_rms`, `temperature_motor`, `current_phase_avg`
- `pressure_level`, `rpm`, `hours_since_maintenance`
- `rul_hours`

`ambient_temp`, `machine_type`, and `operating_mode` are used when available. If a required feature is absent, the training code reports it.

## Setup (Windows)
```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If TensorFlow installation fails on your Python version, use a supported Python version listed in TensorFlow's installation documentation (commonly Python 3.10–3.12 depending on TensorFlow release).

## Run the dashboard
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (normally http://localhost:8501), upload the complete CSV, inspect the cleaning report, download the cleaned CSV, and train the model.

## Train from terminal
```bash
python train.py --csv "path/to/your_kaggle_file.csv" --window 12 --epochs 35
```

## Output files
- <img width="731" height="449" alt="Screenshot 2026-12-06 215244" src="https://github.com/user-attachments/assets/d52513be-c4eb-4ed7-b100-28821f7ce2f1" />

- <img width="953" height="415" alt="Screenshot 2026-12-06 215312" src="https://github.com/user-attachments/assets/7971e4e6-3648-41cd-8d8c-fc4c2d2edf25" />

- <img width="959" height="506" alt="Screenshot 2026-12-06 215326" src="https://github.com/user-attachments/assets/3d2ac136-c3b1-4fae-8c0b-e5589da2a97b" />

- <img width="959" height="507" alt="Screenshot 2026-12-06 215340" src="https://github.com/user-attachments/assets/4913a4e5-84f5-4890-88c0-b80503d31aa1" />

## Methodology notes
- Data is sorted by machine and timestamp.
- Sequences are created independently for each machine.
- A chronological 80/20 sequence split is used rather than a random split.
- Feature scaling is fitted on training sequences only.
- RUL target values are not imputed; rows without genuine labels are excluded.
- Current implementation is an offline CSV training/demo dashboard. Live ESP32/ThingSpeak ingestion is a separate integration stage.

## Health alert thresholds
The dashboard example uses illustrative thresholds: <=24 hours CRITICAL, <=72 hours WARNING, otherwise NORMAL. These are configurable demonstration thresholds, not validated industrial safety limits. Set them using domain requirements and validated experiments before real deployment.
