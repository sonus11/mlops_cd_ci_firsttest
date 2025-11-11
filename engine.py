import numpy as np

# --- 2. The Blueprint (Our "Forged" Model) ---
class MyLinearRegression:
    def __init__(self, learning_rate, n_iterations=100):
        # --- Hyperparameters ---
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        
        # --- Parameters (The "Knobs") ---
        # We start with random guesses for m and b
        self.m = 0.0 # slope
        self.b = 0.0 # intercept

    def predict(self, X):
        # This is the simple line formula: y = mx + b
        return self.m * X + self.b

    def fit(self, X, y):
        """ This is where the Gradient Descent "Forge" happens! """
        
        n_samples = len(X)
        history = [] # To store the loss
        
        # Run the Gradient Descent loop
        for i in range(self.n_iterations):
            
            # --- Step A: Make a prediction ---
            y_predicted = self.predict(X)
            
            # --- Step B: Calculate the Error (Loss) ---
            # We use Mean Squared Error (MSE)
            loss = np.mean((y - y_predicted)**2)
            history.append(loss)
            
            # --- Step C: Calculate the Gradients (The "Slopes") ---
            # (This is the calculus part, provided for you)
            # Derivative of Loss with respect to 'm'
            dm = (-2 / n_samples) * np.sum(X * (y - y_predicted))
            
            # Derivative of Loss with respect to 'b'
            db = (-2 / n_samples) * np.sum(y - y_predicted)
            
            # --- Step D: Update the Weights (The "Knobs") ---
            # This is our Gradient Descent engine in action
            self.m = self.m - (self.learning_rate * dm)
            self.b = self.b - (self.learning_rate * db)
            
            if (i+1) % 10 == 0:
                print(f"Iteration {i+1}/{self.n_iterations}, Loss: {loss:.4f}")
        
        return history