from nfl_big_data_bowl_2027.data import list_files, load_csv

# First run downloads the competition via kagglehub (needs Kaggle credentials:
# run `kagglehub.login()` once, or set KAGGLE_USERNAME / KAGGLE_KEY).
# After that it's cached, so no per-computer paths are needed.

print(list_files())

players = load_csv("player_career_successes")

print(players)
