import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class FuzzyFeatureGenerator:
    def __init__(self):
        self.membership_functions = {}

    def _trimf(self, x, params):
        """
        Triangular membership function.
        params: [a, b, c]
        """
        a, b, c = params
        if a == b: # Handle edge case for left-bound
            return np.maximum(0, np.minimum(1, (c - x) / (c - b)))
        if b == c: # Handle edge case for right-bound
            return np.maximum(0, np.minimum((x - a) / (b - a), 1))
            
        return np.maximum(0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))

    def fit(self, df, column, n_sets=3, labels=None):
        """
        Automatically determine fuzzy sets based on quantiles.
        """
        if labels is None:
            labels = ['Low', 'Medium', 'High']
        
        # simple quantile-based centers
        min_val = df[column].min()
        max_val = df[column].max()
        
        # We can use quantiles to find peaks
        q1 = df[column].quantile(0.25)
        q2 = df[column].quantile(0.50)
        q3 = df[column].quantile(0.75)
        
        # Define 3 sets: Low, Medium, High
        # Low: starts at min, peak at min, ends at q2
        # Medium: starts at q1, peak at q2, ends at q3 (approx) -> widened to min/max for overlap
        # High: starts at q2, peak at max, ends at max
        
        # Better approach for 3 sets:
        # Low: [min, min, median]
        # Medium: [min, median, max]
        # High: [median, max, max]
        # This provides full coverage.
        
        self.membership_functions[column] = {
            labels[0]: [min_val, min_val, q2],
            labels[1]: [min_val, q2, max_val], # Wide medium
            labels[2]: [q2, max_val, max_val]
        }
        
        print(f"Fuzzy sets for {column}: {self.membership_functions[column]}")

    def transform(self, df, column):
        """
        Generate fuzzy features for a column.
        Returns a DataFrame with new columns.
        """
        if column not in self.membership_functions:
            raise ValueError(f"Feature {column} not fitted yet.")
        
        new_feats = {}
        input_data = df[column].values
        
        for label, params in self.membership_functions[column].items():
            new_feats[f"{column}_{label}"] = self._trimf(input_data, params)
            
        return pd.DataFrame(new_feats, index=df.index)

    def plot_membership(self, column):
        """
        Plot the membership functions for a column.
        """
        if column not in self.membership_functions:
            return
        
        sets = self.membership_functions[column]
        x = np.linspace(
            min(p[0] for p in sets.values()), 
            max(p[2] for p in sets.values()), 
            500
        )
        
        plt.figure(figsize=(10, 5))
        for label, params in sets.items():
            y = self._trimf(x, params)
            plt.plot(x, y, label=label)
            
        plt.title(f"Fuzzy Sets for {column}")
        plt.legend()
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    # Test
    data = pd.DataFrame({'len': np.random.randint(0, 1000, 100)})
    fuzzy = FuzzyFeatureGenerator()
    fuzzy.fit(data, 'len')
    feats = fuzzy.transform(data, 'len')
    print(feats.head())
