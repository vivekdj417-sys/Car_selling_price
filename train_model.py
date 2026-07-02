import pandas as pd
import pickle
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score

car = pd.read_csv('Car details v3.csv')


def ok(fuel):
    if fuel == 'Diesel':
        return 1
    elif fuel == 'Petrol':
        return 2
    elif fuel == 'CNG':
        return 3
    else:
        return 4


def se(seller_type):
    if seller_type == 'Individual':
        return 1
    elif seller_type == 'Dealer':
        return 2
    else:
        return 3


def ow(owner):
    if owner == 'First Owner':
        return 1
    elif owner == 'Second Owner':
        return 2
    elif owner == 'Third Owner':
        return 3
    else:
        return 4

car = car.copy()
car['name'] = car['name'].str.split(' ').str[:2].str.join(' ')
car['fuel'] = car['fuel'].apply(ok)
car['seller_type'] = car['seller_type'].apply(se)
car['transmission'] = car['transmission'].apply(lambda x: 1 if x == 'Manual' else 2)
car['owner'] = car['owner'].apply(ow)
car['engine'] = pd.to_numeric(car['engine'].astype(str).str.split(' ').str[0], errors='coerce')
car['mileage'] = pd.to_numeric(car['mileage'].astype(str).str.split(' ').str[0], errors='coerce')
car['max_power'] = pd.to_numeric(car['max_power'].astype(str).str.split(' ').str[0], errors='coerce')
car['torque'] = pd.to_numeric(car['torque'].astype(str).str.extract(r'(\d+\.?\d*)')[0], errors='coerce')
car['power_per_torque'] = car['max_power'] / car['torque'].replace(0, 1)
car['power_efficiency'] = car['mileage'] / car['max_power'].replace(0, 1)
car['torque_per_seat'] = car['torque'].replace(0, 1) / car['seats'].replace(0, 1)
car['age'] = 2026 - car['year']
car['km_per_year'] = car['km_driven'] / car['age'].replace(0, 1)
car = car.dropna()

feature_cols = [
    'name','year','km_driven','fuel','seller_type','transmission','owner','mileage','engine','max_power','torque','seats','age','km_per_year','power_per_torque','power_efficiency','torque_per_seat'
]
X = car[feature_cols]
y = car['selling_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

column_trans = make_column_transformer(
    (OneHotEncoder(handle_unknown='ignore'), ['name']),
    remainder='passthrough'
)
pipe = make_pipeline(column_trans, RandomForestRegressor(n_estimators=120, random_state=42))
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
print('R2 score:', r2_score(y_test, pred))

with open('RandomForestRegressor.pkl', 'wb') as f:
    pickle.dump(pipe, f)

print('Saved new model to RandomForestRegressor.pkl')
