import numpy as np
from engine import MyLinearRegression
import pickle # The "saving" tool

print("--- STARTING FORGE (Training Model) ---")

# 1. Load data
X_train = np.array([500, 700, 900, 1100, 1300])
y_train = np.array([150, 200, 300, 350, 420])

# 2. Create and train the model
model = MyLinearRegression(learning_rate=0.00000001, n_iterations=1000)
model.fit(X_train, y_train)

print(f"Model forged! m={model.m}, b={model.b}")

# 3. Save the forged model to a file
# 'wb' means "write binary" (how pickle saves objects)
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved to model.pkl")
print("--- FORGE COMPLETE ---")