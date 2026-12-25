# ECG Arrhythmia Detector
Classifies heartbeats from the MIT-BIH database as Normal (N),
Supraventricular (S) or Ventricular (V). Student demo, not for diagnosis.

## Results on unseen patients
| Class | Precision | Recall |
|---|---|---|
| N | 0.95 | 0.96 |
| S | 0.56 | 0.03 |
| V | 0.61 | 0.84 |

## Limitations
- Detection of S beats is poor.
- Uses expert-annotated beat positions.

## How to run
pip install -r requirements.txt
python step5.py
python train.py
streamlit run app.py
