import wfdb, joblib
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.signal import butter, filtfilt

st.title('ECG Arrhythmia Detector')
st.caption('Student demo only, not for diagnosis')
import os

if not os.path.exists("data"):
    wfdb.dl_database('mitdb', 'data')

p = st.selectbox('Choose a test patient', [100,103,105,200,210,221,233])
rec = wfdb.rdrecord(str(p), pn_dir='mitdb')
ann = wfdb.rdann(str(p), 'atr', pn_dir='mitdb')
b, a = butter(3, [0.5, 40], btype='bandpass', fs=360)
clean = filtfilt(b, a, rec.p_signal[:, 0])

marks = ['N','L','R','e','j','A','a','J','S','V','E','F','/','f','Q']
peaks = [s for s, t in zip(ann.sample, ann.symbol) if t in marks]
usual = np.median(np.diff(peaks))

X, pos = [], []
for i in range(1, len(peaks) - 1):
    s = peaks[i]
    if 90 <= s < len(clean) - 162:
        gaps = [(s - peaks[i-1]) / usual, (peaks[i+1] - s) / usual]
        X.append(list(clean[s-90 : s+162]) + gaps)
        pos.append(s)

pred = joblib.load('model.pkl').predict(np.array(X))
for name, code in [('Normal','N'), ('Supraventricular','S'), ('Ventricular','V')]:
    st.write(name, 'beats:', int((pred == code).sum()))

start = st.slider('Start time (seconds)', 0, 1790, 0) * 360
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(range(start, start + 3600), clean[start:start+3600])
for s, label in zip(pos, pred):
    if start <= s < start + 3600 and label != 'N':
        ax.plot(s, clean[s], 'ro')
        ax.text(s, clean[s], label)
st.pyplot(fig)

