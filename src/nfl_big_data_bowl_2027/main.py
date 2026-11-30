import pandas
import os

# Uncomment to setup dataset
# import kagglehub
# kagglehub.login()
# # Download latest version
# path = kagglehub.competition_download('nfl-big-data-bowl-2027')

# print("Path to competition files:", path)


dhvan_path = "/home/dhvan/.cache/kagglehub/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"
hong_path = ""

# Change this for your computer
path = dhvan_path

files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
print(files)

players = pandas.read_csv(path + "/players.csv")

print(players)