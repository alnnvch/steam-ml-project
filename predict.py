# function to actually predict the game's rating based on the inputs. This function uses the final
# neural network model

import joblib
import torch
import pandas as pa
from model import Net

scaler = joblib.load("scaler.joblib")
model = Net(32, 16)
model.load_state_dict(torch.load("final_model.pt"))
model.eval()

COLUMNS = ['Price', 'release_year', 'release_month', 'Action', 'Adventure', 'Casual', 'Indie', 'Massively Multiplayer', 'Racing', 'RPG', 'Simulation', 'Sports', 'Strategy']
GENRES = COLUMNS[3:]
NUMERIC = ['Price', 'release_year', 'release_month']
MIN_YEAR = 1997 
#print(pa.read_csv("model_data.csv")["release_year"].min()) came from here
MAX_YEAR = 2026
#print(pa.read_csv("model_data.csv")["release_year"].max())

# fist is safety checks, if the inputs are valid
def predict(genres, year, month, price):
    for g in genres:
        if g not in GENRES:
            raise ValueError(f"Unknown genre {g}")
    if not (MIN_YEAR <= year <= MAX_YEAR):
        raise ValueError(f"Year must be between {MIN_YEAR} and {MAX_YEAR}")
    row = dict.fromkeys(COLUMNS, 0)
    row['Price'] = price
    row['release_year'] = year
    row['release_month'] = month
    for g in genres:
        row[g] = 1
    one_row = pa.DataFrame([row])[COLUMNS]
    one_row[NUMERIC] = scaler.transform(one_row[NUMERIC])
    x = torch.tensor(one_row.values, dtype=torch.float32)
    with torch.no_grad():
        prob = torch.sigmoid(model(x))
    return prob.item()
print(predict(["Action", "RPG"], 2022, 6, 19.99))
print(predict(["Indie", "Casual"], 2022, 6, 4.99))
print(predict(["Massively Multiplayer"], 2022, 6, 19.99))