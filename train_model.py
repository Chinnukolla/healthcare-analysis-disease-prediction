import os
import pickle
import random

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "disease_symptoms.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "model"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    DATASET_PATH
)

df = df.fillna("")


print()
print("=" * 60)
print("HEALTHAI MODEL TRAINING")
print("=" * 60)

print(
    "Diseases:",
    df["disease"].nunique()
)

print(
    "Dataset rows:",
    len(df)
)


# ============================================================
# EXTRACT SYMPTOMS
# ============================================================

symptom_columns = [
    column
    for column in df.columns
    if column.startswith("symptom_")
]


all_symptoms = set()

disease_profiles = {}


for _, row in df.iterrows():

    disease = str(
        row["disease"]
    ).strip()

    symptoms = set()

    for column in symptom_columns:

        value = str(
            row[column]
        ).strip().lower()

        if value:

            symptoms.add(
                value
            )

            all_symptoms.add(
                value
            )

    disease_profiles[
        disease
    ] = symptoms


feature_names = sorted(
    all_symptoms
)


print(
    "Unique symptoms:",
    len(feature_names)
)


# ============================================================
# CREATE TRAINING DATA
# ============================================================

X = []
y = []


random.seed(42)


for disease, symptoms in disease_profiles.items():

    symptoms = list(symptoms)

    # Full profile
    X.append([
        1 if symptom in symptoms else 0
        for symptom in feature_names
    ])

    y.append(disease)

    # Create additional symptom combinations
    for _ in range(30):

        selected = set(
            symptoms
        )

        # Remove some symptoms
        remove_count = random.randint(
            0,
            max(0, len(symptoms) // 2)
        )

        if remove_count > 0:

            remove_items = random.sample(
                symptoms,
                min(
                    remove_count,
                    len(symptoms)
                )
            )

            for item in remove_items:

                selected.discard(
                    item
                )

        X.append([
            1 if symptom in selected else 0
            for symptom in feature_names
        ])

        y.append(disease)


X = np.array(X)

y = np.array(y)


print(
    "Training samples:",
    len(X)
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# MODEL
# ============================================================

model = RandomForestClassifier(

    n_estimators=300,

    max_depth=18,

    min_samples_split=2,

    min_samples_leaf=1,

    random_state=42,

    n_jobs=-1
)


print()
print("Training model...")

model.fit(
    X_train,
    y_train
)


# ============================================================
# EVALUATION
# ============================================================

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)


print()
print(
    "Model accuracy:",
    round(accuracy * 100, 2),
    "%"
)


# ============================================================
# SAVE MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "disease_model.pkl"
)

features_path = os.path.join(
    MODEL_DIR,
    "feature_names.pkl"
)

disease_names_path = os.path.join(
    MODEL_DIR,
    "disease_names.pkl"
)

encoder_path = os.path.join(
    MODEL_DIR,
    "encoder.pkl"
)


with open(
    model_path,
    "wb"
) as file:

    pickle.dump(
        model,
        file
    )


with open(
    features_path,
    "wb"
) as file:

    pickle.dump(
        feature_names,
        file
    )


with open(
    disease_names_path,
    "wb"
) as file:

    pickle.dump(
        sorted(
            disease_profiles.keys()
        ),
        file
    )


# Kept for compatibility with your existing project
with open(
    encoder_path,
    "wb"
) as file:

    pickle.dump(
        {
            "type": "symptom_binary_encoder",
            "features": feature_names
        },
        file
    )


print()
print("=" * 60)
print("MODEL TRAINING COMPLETE")
print("=" * 60)

print()
print(
    "Model:",
    model_path
)

print(
    "Features:",
    features_path
)

print(
    "Diseases:",
    disease_names_path
)

print()
print(
    "Total diseases:",
    len(disease_profiles)
)

print(
    "Total symptoms:",
    len(feature_names)
)

print()
print("You can now start Flask.")