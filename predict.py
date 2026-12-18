import joblib
import pandas as pd

new_cars = pd.DataFrame({
    'brand': ['Toyota', 'BMW', 'Volkswagen'],
    'age_years': [5, 3, 8],
    'mileage_km': [75000, 42000, 130000],
    'engine_liters': [1.6, 2.0, 1.8],
    'horsepower': [125, 190, 150],
    'previous_owners': [1, 2, 3],
    'fuel_type': ['petrol', 'diesel', 'petrol'],
    'transmission': ['automatic', 'automatic', 'manual'],
    'condition': ['excellent', 'good', 'fair'],
    'region': ['north', 'west', 'central']
})

model = joblib.load('models/random_forest.pkl')
predict = model.predict(new_cars)
print(predict)

