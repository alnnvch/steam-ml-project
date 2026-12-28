# prepare the features and the target
import pandas as pa

df = pa.read_csv("steam_games_trimmed.csv")
df["Reviews"] = df["Positive"] + df["Negative"]
df["Rating"] = df["Positive"] / df["Reviews"] * 100

# keep the games with at least 50 reviews, as decided in 01-explore
df = df.loc[df["Reviews"] >= 50].copy()

# genre labels separated
groups = {
    "game_genres": {
        "Indie", "Adventure", "Action", "Casual", "Simulation",
        "RPG", "Strategy", "Sports", "Racing", "Massively Multiplayer",
    },
    "software_types": {
        "Utilities", "Design & Illustration", "Animation & Modeling",
        "Video Production", "Game Development", "Education",
        "Audio Production", "Software Training", "Web Publishing",
        "Photo Editing", "Accounting", "Movie",
    },
}

# splitting the genres
def split_genres(value):
    if pa.isna(value):
        return []
    return [label.strip() for label in str(value).split(",") if label.strip()]


df["genre_labels"] = df["Genres"].apply(split_genres)

for column, allowed_labels in groups.items():
    df[column] = df["genre_labels"].apply(
        lambda row_labels: [label for label in row_labels if label in allowed_labels]
    )

# dropping software and other non-game products, so the model only sees games
non_game_mask = df["software_types"].apply(len) > 0
print("Software/non-game rows removed:", non_game_mask.sum())
df = df.loc[~non_game_mask].copy()
print("Remaining rows:", len(df))

# choosing the target for the model, 1 if at least 80% of reviews are positive, 0 otherwise
y = (df["Rating"] >= 80).astype(int)

# Features known at launch 
# Left out on purpose: Positive/Negative/Reviews/Rating (they define the target),
# and playtime, owners and Peak CCU (measured after release)
release = pa.to_datetime(df["Release date"], errors="coerce")
df["release_year"] = release.dt.year
df["release_month"] = release.dt.month

genre_names = [
    "Action", "Adventure", "Casual", "Indie", "Massively Multiplayer",
    "Racing", "RPG", "Simulation", "Sports", "Strategy",
]
genre_dummies = (
    df["game_genres"].str.join(",").str.get_dummies(sep=",")
    .reindex(columns=genre_names, fill_value=0)
)

X = pa.concat(
    [df[["Price", "release_year", "release_month"]], genre_dummies], axis=1
)

# checks
print("X shape:", X.shape, "| y shape:", y.shape)
print("Missing values in X:", X.isna().sum().sum())
print("Share well rated:", round(y.mean(), 3))
print("Baseline accuracy:", round(max(y.mean(), 1 - y.mean()), 3))
print(genre_dummies.sum().sort_values(ascending=False))

# save for the training 
model_data = X.copy()
model_data["target"] = y
model_data.to_csv("model_data.csv", index=False)
print("Saved model_data.csv")