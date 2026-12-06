import pandas as pd
import numpy as np

# Simulate 3D printing results for the belt clip
data = {
    'temp': np.random.randint(180, 245, 200),
    'speed': np.random.randint(30, 80, 200),
    'infill': np.random.choice([20, 40, 60, 80], 200),
}
df = pd.DataFrame(data)

# Physics-informed label: High speed + Low temp = high warpage risk
# Warpage (1) or No Warpage (0)
df['warpage'] = np.where((df['temp'] < 205) | (df['speed'] > 75), 1, 0)
df.to_csv('am_dataset.csv', index=False)
print("am_dataset.csv created successfully.")