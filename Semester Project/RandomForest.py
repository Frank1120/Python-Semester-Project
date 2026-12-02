import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Features:
# Study hours, practice problems, sleep hours
X = np.array([
    [1, 10, 6],
    [2, 20, 7],
    [3, 30, 5],
    [4, 40, 8],
    [5, 50, 6],
    [6, 60, 7],
    [7, 70, 5],
    [8, 80, 8],
    [2, 20, 5],
    [5, 50, 8]
])

# Labels: 0 = Fail, 1 = Pass
y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

model.fit(X, y)

# Predict a new student
new_student = [[6, 60, 8]]

prediction = model.predict(new_student)
probability = model.predict_proba(new_student)[0, 1]

print("Prediction:", "Pass" if prediction[0] else "Fail")
print("Probability of passing:", round(probability, 3))
