# steam-ml-project
Can a neural network predict, from information known at release, whether a Steam game will be well rated? This project builds the data pipeline, a logistic regression baseline and a PyTorch network, compares them honestly on held-out data, and wraps the final model in a simple prediction function.

## Question and data
- **Target:** a game is "well rated" if at least 80% of its reviews are positive.
- **Games used:** only games with at least 50 reviews (ratings from fewer reviews are noisy), with software and other non-game products removed: 30,167 games, 55.3% of them well rated. Always guessing "well rated" is therefore right 55.3% of the time, which is the minimum to beat.
- **Source:** Steam Games dataset on Kaggle maintained by Fronkon Games https://www.kaggle.com/datasets/fronkongames/steam-games-dataset. The data comes from Steam API and Steam Spy. Downloaded on 08/12/2026. The dataset is updated weakly, so a new download might give different numbers.

## Features
13 inputs known at release: price, release year, release month and ten genres (one 0/1 column each).

Left out on purpose: positive/negative reviews (they define the target), average playtime, estimated owners and peak players (only known after release, and they move with success), and publisher names (thousands of values the model could memorize).

## Method
- Stratified 70/15/15 split into train, validation and test sets (seed 42). Numeric columns are scaled with a scaler fitted on the training set only.
- Baseline: logistic regression.
- Network (final model): 13 - 32 - 16 - 1 with ReLU, `BCEWithLogitsLoss`, Adam (lr 0.001), 300 epochs.
- All choices (network size, epochs, ReLU) were made on the validation set. The test set was used once, for the final models.

## Results
| Model | Val accuracy | Val AUC | Test accuracy | Test AUC |
|---|---|---|---|---|
| Always guess "well rated" | 55.3% | 0.50 | 55.3% | 0.50 |
| Logistic regression | 61.6% | 0.662 | 60.2% | 0.636 |
| Network without ReLU | 61.6% | 0.662 | | |
| **Network with ReLU (32/16)** | **64.1%** | **0.686** | **62.9%** | **0.669** |

The test set has about 4,500 games, so each accuracy is uncertain by roughly ±1.4 points. The network's lead over logistic regression (about 2.7 points) held on the test set.
![Loss curves](training_curve.png)

## Experiments (validation set)
- **Network size:** the smallest network (8/4, 153 parameters) underfits (62.8%). 32/16 and 64/32 tie: over five seeds, 64.0% ± 0.2 and 64.3% ± 0.4. 128/64 starts to overfit (training loss 0.612, validation loss 0.637). I chose 32/16, the simpler one. Results are in `experiments.csv` and `seed_experiment.csv`.
- **Longer training:** at 1,500 epochs the network overfits. Validation accuracy falls from 64.1% to 63.3% and AUC from 0.686 to 0.667, while training loss keeps dropping. Validation loss is lowest around epoch 260 and flat until about 300. ![Longer training](longer_training.png)
- **What the ReLUs add:** without them, the network is just a stack of linear layers and matches logistic regression exactly (61.6%, AUC 0.662). The nonlinearity accounts for the gain (one run each).

## What the baseline model learned
In the logistic regression, Massively Multiplayer is the strongest negative signal, release year has a small positive effect, and price and release month hardly matter. These are associations, not causes.

## Prediction demo
`predict.py` loads the saved model and scaler:

```python
predict(["Indie", "Casual"], 2022, 6, 4.99)   # about 0.83
```

The output is the probability that a game with these traits is rated at least 80%. As a sanity check, 89% of the 46 games in the data with exactly those genres, a price of 3 to 7 and a release year of 2021 to 2023 were well rated. The overall rate is 55%, and with a test AUC of 0.67 the output is a nudge from the average, not a verdict.

## Limits
- The signal is weak: launch-time information (genre, price, date) says little about how much players like a game.
- One data split and one test run; the differences between close models are within noise.
- The 50-review filter removes very new games, so recent years are under-represented.
- The 80% cut-off is just a choice, not a rule.

## How to run
```
pip install -r requirements.txt
python 01_explore.py
python 02_features.py
python 03_baseline.py
python 04_nn.py                  # final model, test score, saves final_model.pt and runs the validation experiments
python predict.py
```
`data_prep.py` (split and scaling) and `model.py` (the network) are shared by several scripts.

