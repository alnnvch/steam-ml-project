# exploring the data set
import pandas as pa
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import matplotlib


df = pa.read_csv('steam_games_trimmed.csv')

# creating two new columns
df['Reviews'] = df['Positive'] + df['Negative']
df["Rating"] = df['Positive'] / df['Reviews'] * 100


print(df.shape)
print(df.head())
print(df.columns)
print(df['Rating'].describe())

# creating a histogram
plt.hist(df['Rating'], bins=50)
plt.title('Share of positive reviews per game')
plt.xlabel("Rating (% positive)")
plt.ylabel("Number of games")
plt.savefig("rating_hist.png", dpi=150)
print("saved to:", os.path.abspath("rating_hist.png"))
plt.close()

# deciding which games to keep: games with at least 50 reviews seemed like a good balance to me, since
# fewer reviews as a minimum would make the data noisy and more reviews would shrink the data too much
for m in [10, 50, 100]:
    subset = df[df["Reviews"] >= m]
    share_good = (subset["Rating"] >= 80).mean()
    print(m, len(subset), round(share_good, 3))