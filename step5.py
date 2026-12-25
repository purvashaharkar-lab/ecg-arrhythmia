import wfdb
import numpy as np
from scipy.signal import butter, filtfilt

wfdb.dl_database('mitdb', 'data')   # downloads the data

# patients for learning and for testing
train_ids = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
test_ids = [100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234]

# N = normal, S = early upper-chamber, V = lower-chamber
groups = {'N':'N', 'L':'N', 'R':'N', 'e':'N', 'j':'N',
          'A':'S', 'a':'S', 'J':'S', 'S':'S',
          'V':'V', 'E':'V'}
all_beats = list(groups) + ['F', '/', 'f', 'Q']
b, a = butter(3, [0.5, 40], btype='bandpass', fs=360)

def collect(ids):
    X, y = [], []
    for p in ids:
        rec = wfdb.rdrecord(f'data/{p}')
        ann = wfdb.rdann(f'data/{p}', 'atr')
        clean = filtfilt(b, a, rec.p_signal[:, 0])
        beats = [(s, t) for s, t in zip(ann.sample, ann.symbol) if t in all_beats]
        usual = np.median(np.diff([s for s, t in beats]))

        for i in range(1, len(beats) - 1):
            s, t = beats[i]
            if t in groups and 90 <= s < len(clean) - 162:
                before = (s - beats[i-1][0]) / usual
                after = (beats[i+1][0] - s) / usual
                X.append(list(clean[s-90 : s+162]) + [before, after])
                y.append(groups[t])
    return np.array(X), np.array(y)

X_train, y_train = collect(train_ids)
X_test, y_test = collect(test_ids)
np.savez('beats.npz', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)

print('Learning beats:', np.unique(y_train, return_counts=True))
print('Testing beats:', np.unique(y_test, return_counts=True))