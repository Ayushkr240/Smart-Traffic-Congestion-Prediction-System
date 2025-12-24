from preprocess import preprocess
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

X_train, X_test, y_train, y_test = preprocess()

model = RandomForestClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained successfully.")
print("Accuracy:", acc)
