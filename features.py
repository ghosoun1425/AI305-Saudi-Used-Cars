"""features.py - cleaning + feature engineering shared by the notebook and the API.
Everything here is row-level (no statistics learned from data), except the two
lists top_types / top_makes which are learned from the TRAIN set only and passed in."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REF_YEAR = 2022   # newest year in the data, used to compute the car age
LUXURY = {"Mercedes", "BMW", "Lexus", "Land Rover", "Porsche", "Bentley", "Rolls-Royce", "Maserati",
          "Ferrari", "Aston Martin", "Jaguar", "Cadillac", "Infiniti", "Lincoln", "Audi", "Lamborghini"}

CAT_COLS = ["Type", "Make", "Region", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type"]


def clean_raw(df):
    """Fix the problems of the raw file."""
    df = df.copy()
    df = df.drop_duplicates(subset="Link")                   # same ad scraped twice
    df = df.drop(columns=[c for c in ["Link", "Condition"] if c in df.columns])
    df = df.drop_duplicates()                                # same car re-posted under a new link (identical in every column)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")   # the text 'Negotiable' becomes NaN
    df.loc[df["Price"] <= 0, "Price"] = np.nan                   # a price of 0 is also "no price"
    df.loc[df["Price"] < 3000, "Price"] = np.nan                 # ~1,000 SAR for a 2020 car is a monthly installment or a typo
    df.loc[df["Mileage"] > 1_000_000, "Mileage"] = np.nan        # impossible mileage -> unknown
    df["Negotiable"] = df["Negotiable"].astype(str)
    return df.reset_index(drop=True)


def add_features(df, top_types, top_makes):
    X = df.copy()
    X["Car_Age"] = (REF_YEAR - X["Year"]).clip(lower=0)
    X["Km_per_year"] = X["Mileage"] / X["Car_Age"].clip(lower=1)
    X["Is_Luxury"] = X["Make"].isin(LUXURY).astype(int)
    X["Type_grp"] = X["Type"].where(X["Type"].isin(top_types), "Other")
    X["Make_grp"] = X["Make"].where(X["Make"].isin(top_makes), "Other")
    if "Price" not in X.columns:
        X["Price"] = np.nan
    X["Log_Price"] = np.log1p(X["Price"])
    X["Price_missing"] = X["Price"].isna().astype(int)
    X["Fuel_Group"] = np.where(X["Fuel_Type"] == "Gas", "Gas", "Diesel_or_Hybrid")
    for c in CAT_COLS + ["Type_grp", "Make_grp", "Fuel_Group"]:
        if c in X.columns:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def build_preprocessor(num_cols, cat_cols):
    num = Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
    cat = Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


# feature lists used by the models
REG_NUM = ["Car_Age", "Engine_Size", "Mileage", "Km_per_year", "Is_Luxury"]
REG_CAT = ["Type_grp", "Make_grp", "Region", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type"]
CLF_NUM = REG_NUM + ["Log_Price", "Price_missing"]
