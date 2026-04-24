import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import hashlib, os, random

REGIONS = {
    "North":   ["Delhi","Jaipur","Lucknow","Chandigarh","Amritsar","Agra","Meerut"],
    "South":   ["Chennai","Bangalore","Hyderabad","Tiruppur","Coimbatore","Kochi","Mysore","Madurai"],
    "East":    ["Kolkata","Bhubaneswar","Patna","Guwahati","Ranchi","Cuttack"],
    "West":    ["Mumbai","Pune","Ahmedabad","Surat","Nagpur","Vadodara","Rajkot"],
    "Central": ["Bhopal","Indore","Raipur","Varanasi","Jabalpur","Gwalior"],
}

def get_checksum(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def load_and_preprocess(path, sample_size=60000):
    df = pd.read_csv(path)
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42).reset_index(drop=True)

    df.columns = [c.strip().replace(" ","_") for c in df.columns]
    raw = {c.lower(): c for c in df.columns}

    mapping = {
        "Transaction_Amount": ["transaction_amount","amount","trans_amount"],
        "Product_Category":   ["product_category","category","productcategory"],
        "Customer_Age":       ["customer_age","age","customerage"],
        "Payment_Method":     ["payment_method","paymentmethod","payment"],
        "Device_Used":        ["device_used","device","deviceused"],
        "Quantity":           ["quantity","qty"],
        "Customer_Location":  ["customer_location","location","city"],
        "Is_Fraudulent":      ["is_fraudulent","fraud","fraudulent","is_fraud"],
        "Account_Age_Days":   ["account_age_days","account_age","accountagedays"],
    }
    remap = {}
    for canon, cands in mapping.items():
        for c in cands:
            if c in raw:
                remap[raw[c]] = canon
                break
    df.rename(columns=remap, inplace=True)

    all_cities = [c for cs in REGIONS.values() for c in cs]
    if "Customer_Location" not in df.columns:
        df["Customer_Location"] = [random.choice(all_cities) for _ in range(len(df))]
    else:
        df["Customer_Location"] = df["Customer_Location"].fillna(
            pd.Series([random.choice(all_cities) for _ in range(len(df))]))

    def assign_region(loc):
        for region, cities in REGIONS.items():
            if any(c.lower() in str(loc).lower() for c in cities):
                return region
        return random.choice(list(REGIONS.keys()))

    df["Region"] = df["Customer_Location"].apply(assign_region)

    # Engineer Return Risk
    def return_risk(row):
        score = 0
        cat = str(row.get("Product_Category","")).lower()
        if cat in ["clothing","electronics","footwear","fashion","apparel"]: score += 2
        if float(row.get("Transaction_Amount", 0)) > 500: score += 2
        dev = str(row.get("Device_Used","")).lower()
        if "mobile" in dev or "smartphone" in dev: score += 1
        age = float(row.get("Customer_Age", 30))
        if age < 25: score += 1
        pm = str(row.get("Payment_Method","")).lower()
        if "credit" in pm or "debit" in pm: score += 1
        qty = float(row.get("Quantity", 1))
        if qty > 3: score += 1
        return 1 if score >= 4 else 0

    df["Return_Risk"] = df.apply(return_risk, axis=1)

    cat_cols = ["Product_Category","Payment_Method","Device_Used","Customer_Location","Region"]
    encoders = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col+"_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    feat_cols = [c for c in [
        "Transaction_Amount","Customer_Age","Quantity","Account_Age_Days",
        "Product_Category_enc","Payment_Method_enc","Device_Used_enc","Customer_Location_enc"
    ] if c in df.columns]

    X = df[feat_cols].fillna(0).values.astype(float)
    y_fraud  = df["Is_Fraudulent"].values.astype(int) if "Is_Fraudulent" in df.columns else np.zeros(len(df),int)
    y_return = df["Return_Risk"].values.astype(int)

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    X_tr,X_te,yf_tr,yf_te,yr_tr,yr_te = train_test_split(
        X_sc, y_fraud, y_return, test_size=0.2, random_state=42)

    return {
        "df": df,
        "X_train": X_tr, "X_test": X_te,
        "y_fraud_train": yf_tr, "y_fraud_test": yf_te,
        "y_return_train": yr_tr, "y_return_test": yr_te,
        "scaler": scaler, "encoders": encoders,
        "feature_cols": feat_cols,
        "n_samples": len(df),
        "fraud_rate": float(y_fraud.mean()),
        "return_rate": float(y_return.mean()),
    }
