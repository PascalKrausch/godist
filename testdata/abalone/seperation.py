import pandas as pd

df= pd.read_csv("testdata/abalone/abalone_new.csv", sep=";")

for sex in df["Sex"].unique():
    df_sex = df[df["Sex"] == sex]
    df_sex.to_csv(f"testdata/abalone/abalone_{sex}.csv", index=False, sep=";")