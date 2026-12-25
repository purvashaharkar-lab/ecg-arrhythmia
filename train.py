import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

d = np.load('beats.npz')

# learn from one group of patients
model = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                               random_state=42, n_jobs=-1)
model.fit(d['X_train'], d['y_train'])

# test on different patients
pred = model.predict(d['X_test'])
print(classification_report(d['y_test'], pred))

joblib.dump(model, 'model.pkl')
print('Model saved')
