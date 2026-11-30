import pandas as pd
df = pd.read_csv("testdata/abalone.csv")
df.to_csv("testdata/abalone_new.csv", sep=";", index=False)