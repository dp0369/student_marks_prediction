import numpy
import pandas as pd
import matplotlib.pyplot as plt

data= pd.read_csv("student.csv")
print(data.head())

x = data[['Study_hours','Attendance','Prev_score']]
y = data[['Final_marks']]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)

print("Mean Squared Error : ", mse)
print("R2 Score : ",r2_score)

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("ACtual vs Prediction")
plt.show

study_hours = int(input("Enter the study hours : "))
attendance = int(input("Enter the attendance : "))
prev_score = int(input("Enter the previous score :"))

new_student = [[study_hours, attendance, prev_score]]
predicted_marks = model.predict(new_student)

print("Predicted Marks", predicted_marks[0])

