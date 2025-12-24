import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def preprocess():
    df = pd.read_csv("data/traffic_data.csv")

    # Encode categorical columns
    le_road = LabelEncoder()
    le_weather = LabelEncoder()
    le_target = LabelEncoder()

    df['road_type'] = le_road.fit_transform(df['road_type'])
    df['weather'] = le_weather.fit_transform(df['weather'])
    df['traffic_level'] = le_target.fit_transform(df['traffic_level'])

    X = df.drop("traffic_level", axis=1)
    y = df["traffic_level"]

    return train_test_split(X, y, test_size=0.2, random_state=42)
