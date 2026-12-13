from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import numpy as np



X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
    [7],
    [8],
    [9],
    [10],
    [11],
    [12],
    [13],
    [14],
    [15],
])


y = np.array([
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=50,
)

model = DecisionTreeClassifier(max_depth=3, random_state=50)
model.fit(X_train, y_train)

print("Точність на тестовій вибірці:", model.score(X_test, y_test))
print("Точність на навчальній вибірці:", model.score(X_train, y_train))

tasks_completed = 4
prediction = model.predict([[tasks_completed]])[0]

if prediction == 1:
    print(f"Прогноз для {tasks_completed} завдань: студент отримає оцінку")
else:
    print(f"Прогноз для {tasks_completed} завдань: студент не отримає оцінку")
