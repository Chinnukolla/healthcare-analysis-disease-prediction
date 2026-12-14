from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    jsonify,
    flash
)

import os
import re
import pickle

import pandas as pd
import numpy as np

from functools import lru_cache

from database import (
    init_database,
    create_user,
    authenticate_user,
    save_prediction,
    get_user_predictions,
    get_all_predictions
)


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)

app.secret_key = "healthai_secure_secret_key_change_me"

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# PATHS
# ============================================================

# New trained model is in project_root/model/
MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "voting_model.pkl"
)

FEATURES_PATH = os.path.join(
    MODEL_DIR,
    "feature_columns.pkl"
)

DESCRIPTION_PATH = os.path.join(
    MODEL_DIR,
    "description_lookup.pkl"
)

PRECAUTION_PATH = os.path.join(
    MODEL_DIR,
    "precaution_lookup.pkl"
)

SEVERITY_PATH = os.path.join(
    MODEL_DIR,
    "severity_lookup.pkl"
)

DISEASE_CLASSES_PATH = os.path.join(
    MODEL_DIR,
    "disease_classes.pkl"
)


# ============================================================
# DATASET PATH
# ============================================================

# Used only for optional disease/symptom information fallback.
DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "dataset", "dataset.csv"),
    os.path.join(BASE_DIR, "dataset", "disease_symptoms.csv"),
    os.path.join(BASE_DIR, "dataset.csv"),
]


def find_dataset():
    for path in DATASET_CANDIDATES:
        if os.path.exists(path):
            return path

    return None


DATASET_PATH = find_dataset()


# ============================================================
# DATABASE
# ============================================================

init_database()


# ============================================================
# GLOBAL MODEL VARIABLES
# ============================================================

MODEL = None
FEATURE_NAMES = []
DESCRIPTION_LOOKUP = {}
PRECAUTION_LOOKUP = {}
SEVERITY_LOOKUP = {}
DISEASE_CLASSES = []


# ============================================================
# TEXT HELPERS
# ============================================================

def clean_text(value):
    """
    Normalize symptom/disease text for comparison.
    """

    if value is None:
        return ""

    value = str(value).strip().lower()

    value = value.replace("-", "_")

    value = re.sub(
        r"\s+",
        "_",
        value
    )

    return value


def display_symptom_name(symptom):
    """
    Convert model feature names such as:

        skin_rash

    into:

        Skin Rash
    """

    if not symptom:
        return ""

    text = str(symptom)

    # Special formatting for known model value
    text = text.replace(
        "toxic_look_(typhos)",
        "toxic look (typhos)"
    )

    text = text.replace(
        "_",
        " "
    )

    return text.strip().title()


def normalize_lookup_keys(data):
    """
    Normalize dictionary keys when loading lookup files.
    """

    if not isinstance(data, dict):
        return {}

    result = {}

    for key, value in data.items():
        normalized = clean_text(key)
        result[normalized] = value

    return result


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

    global MODEL
    global FEATURE_NAMES
    global DESCRIPTION_LOOKUP
    global PRECAUTION_LOOKUP
    global SEVERITY_LOOKUP
    global DISEASE_CLASSES

    try:

        required_files = [
            MODEL_PATH,
            FEATURES_PATH,
            DESCRIPTION_PATH,
            PRECAUTION_PATH,
            SEVERITY_PATH,
            DISEASE_CLASSES_PATH
        ]

        missing_files = [
            path
            for path in required_files
            if not os.path.exists(path)
        ]

        if missing_files:

            print("\nMODEL FILE ERROR")

            for path in missing_files:
                print(
                    "Missing:",
                    path
                )

            return False

        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        with open(
            MODEL_PATH,
            "rb"
        ) as file:

            MODEL = pickle.load(file)

        # ----------------------------------------------------
        # FEATURE COLUMNS
        # ----------------------------------------------------

        with open(
            FEATURES_PATH,
            "rb"
        ) as file:

            FEATURE_NAMES = pickle.load(file)

        FEATURE_NAMES = [
            str(feature).strip().lower()
            for feature in FEATURE_NAMES
        ]

        # ----------------------------------------------------
        # DESCRIPTION
        # ----------------------------------------------------

        with open(
            DESCRIPTION_PATH,
            "rb"
        ) as file:

            DESCRIPTION_LOOKUP = pickle.load(file)

        DESCRIPTION_LOOKUP = normalize_lookup_keys(
            DESCRIPTION_LOOKUP
        )

        # ----------------------------------------------------
        # PRECAUTIONS
        # ----------------------------------------------------

        with open(
            PRECAUTION_PATH,
            "rb"
        ) as file:

            PRECAUTION_LOOKUP = pickle.load(file)

        PRECAUTION_LOOKUP = normalize_lookup_keys(
            PRECAUTION_LOOKUP
        )

        # ----------------------------------------------------
        # SEVERITY
        # ----------------------------------------------------

        with open(
            SEVERITY_PATH,
            "rb"
        ) as file:

            SEVERITY_LOOKUP = pickle.load(file)

        SEVERITY_LOOKUP = normalize_lookup_keys(
            SEVERITY_LOOKUP
        )

        # ----------------------------------------------------
        # DISEASE CLASSES
        # ----------------------------------------------------

        with open(
            DISEASE_CLASSES_PATH,
            "rb"
        ) as file:

            DISEASE_CLASSES = pickle.load(file)

        DISEASE_CLASSES = [
            str(item)
            for item in DISEASE_CLASSES
        ]

        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        print(
            "\nAI model loaded successfully."
        )

        print(
            "Model:",
            type(MODEL).__name__
        )

        print(
            "Features:",
            len(FEATURE_NAMES)
        )

        print(
            "Diseases:",
            len(DISEASE_CLASSES)
        )

        print(
            "Descriptions:",
            len(DESCRIPTION_LOOKUP)
        )

        print(
            "Precautions:",
            len(PRECAUTION_LOOKUP)
        )

        print(
            "Severity entries:",
            len(SEVERITY_LOOKUP)
        )

        return True

    except Exception as error:

        MODEL = None
        FEATURE_NAMES = []
        DESCRIPTION_LOOKUP = {}
        PRECAUTION_LOOKUP = {}
        SEVERITY_LOOKUP = {}
        DISEASE_CLASSES = []

        print(
            "\nMODEL LOAD ERROR:",
            error
        )

        return False


MODEL_LOADED = load_model()


# ============================================================
# DATASET
# ============================================================

@lru_cache(maxsize=1)
def load_dataset():

    if not DATASET_PATH:
        return pd.DataFrame()

    try:

        df = pd.read_csv(
            DATASET_PATH
        )

        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        return df.fillna("")

    except Exception as error:

        print(
            "Dataset error:",
            error
        )

        return pd.DataFrame()


# ============================================================
# SYMPTOM LIST
# ============================================================

@lru_cache(maxsize=1)
def get_model_symptoms():

    # IMPORTANT:
    # Always return the exact symptoms used during training.

    return list(FEATURE_NAMES)


# ============================================================
# OPTIONAL DATASET SYMPTOMS
# ============================================================

@lru_cache(maxsize=1)
def get_dataset_symptoms():

    df = load_dataset()

    if df.empty:
        return []

    symptoms = set()

    for column in df.columns:

        column_name = str(
            column
        ).strip().lower()

        if "symptom" not in column_name:
            continue

        for value in df[column]:

            text = clean_text(value)

            if text in [
                "",
                "nan",
                "none",
                "null"
            ]:
                continue

            symptoms.add(text)

    return sorted(symptoms)


# ============================================================
# DISEASE DESCRIPTION
# ============================================================

def get_disease_description(disease):

    if not disease:
        return ""

    key = clean_text(disease)

    value = DESCRIPTION_LOOKUP.get(
        key,
        ""
    )

    if isinstance(value, dict):

        for field in [
            "description",
            "Description",
            "text",
            "value"
        ]:

            if field in value:
                return str(value[field])

    return str(value) if value else ""


# ============================================================
# DISEASE PRECAUTIONS
# ============================================================

def get_disease_precautions(disease):

    if not disease:
        return []

    key = clean_text(disease)

    value = PRECAUTION_LOOKUP.get(
        key,
        []
    )

    if isinstance(value, dict):

        for field in [
            "precautions",
            "Precautions",
            "precaution",
            "value"
        ]:

            if field in value:
                value = value[field]
                break

    if isinstance(value, str):

        # Handle strings saved with separator
        if " | " in value:
            return [
                item.strip()
                for item in value.split(" | ")
                if item.strip()
            ]

        if "," in value:
            return [
                item.strip()
                for item in value.split(",")
                if item.strip()
            ]

        return [
            value.strip()
        ] if value.strip() else []

    if isinstance(value, (list, tuple)):

        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    return []


# ============================================================
# SYMPTOM SEVERITY
# ============================================================

def calculate_symptom_severity(selected_symptoms):

    weights = []

    details = []

    for symptom in selected_symptoms:

        key = clean_text(symptom)

        weight = SEVERITY_LOOKUP.get(
            key
        )

        if weight is None:

            details.append({
                "symptom": symptom,
                "weight": None
            })

            continue

        try:

            numeric_weight = float(
                weight
            )

            weights.append(
                numeric_weight
            )

            details.append({
                "symptom": symptom,
                "weight": numeric_weight
            })

        except (
            TypeError,
            ValueError
        ):

            details.append({
                "symptom": symptom,
                "weight": None
            })

    if not weights:

        return {
            "total": 0,
            "average": 0,
            "count": 0,
            "details": details
        }

    total = sum(weights)

    average = total / len(weights)

    return {
        "total": round(total, 2),
        "average": round(average, 2),
        "count": len(weights),
        "details": details
    }


# ============================================================
# CONDITION LABEL
# ============================================================

def determine_condition(percentage):

    if percentage >= 80:
        return "High Match"

    if percentage >= 60:
        return "Moderate Match"

    if percentage >= 40:
        return "Low Match"

    return "Weak Match"


# ============================================================
# MATCH SELECTED SYMPTOMS AGAINST DISEASE
# ============================================================

def get_matched_symptoms(
    disease,
    selected_symptoms
):

    selected = {
        clean_text(symptom)
        for symptom in selected_symptoms
    }

    if not selected:
        return []

    df = load_dataset()

    if df.empty:
        return []

    # Find disease column safely
    disease_column = None

    for column in df.columns:

        if str(column).strip().lower() == "disease":
            disease_column = column
            break

    if disease_column is None:
        return []

    disease_rows = df[
        df[disease_column]
        .astype(str)
        .str.strip()
        .str.lower()
        == str(disease).strip().lower()
    ]

    if disease_rows.empty:
        return []

    disease_symptoms = set()

    for column in df.columns:

        if "symptom" not in str(
            column
        ).lower():

            continue

        for value in disease_rows[column]:

            symptom = clean_text(value)

            if symptom:
                disease_symptoms.add(
                    symptom
                )

    matched = sorted(
        selected.intersection(
            disease_symptoms
        )
    )

    return matched


# ============================================================
# TOP PREDICTIONS
# ============================================================

def get_top_predictions(
    feature_vector,
    limit=5
):

    if MODEL is None:
        return []

    try:

        probabilities = MODEL.predict_proba(
            feature_vector
        )[0]

        classes = list(
            MODEL.classes_
        )

        indexes = np.argsort(
            probabilities
        )[::-1]

        predictions = []

        for index in indexes[:limit]:

            disease = str(
                classes[index]
            )

            probability = float(
                probabilities[index] * 100
            )

            predictions.append({
                "disease": disease,
                "percentage": round(
                    probability,
                    2
                )
            })

        return predictions

    except Exception as error:

        print(
            "Top prediction error:",
            error
        )

        return []


# ============================================================
# MAIN DISEASE PREDICTION
# ============================================================

def predict_disease(
    selected_symptoms
):

    if not selected_symptoms:

        return {
            "disease": "No Symptoms Selected",
            "percentage": 0,
            "condition": "Unable to Predict",
            "matched": [],
            "causes": "Please select symptoms.",
            "treatment": "Select at least one symptom before generating a prediction.",
            "description": "",
            "precautions": [],
            "severity": {
                "total": 0,
                "average": 0,
                "count": 0,
                "details": []
            },
            "top_predictions": []
        }

    if MODEL is None:

        return {
            "disease": "Model Not Available",
            "percentage": 0,
            "condition": "Model Error",
            "matched": [],
            "causes": "The trained VotingClassifier could not be loaded.",
            "treatment": "Check the model folder and restart Flask.",
            "description": "",
            "precautions": [],
            "severity": {
                "total": 0,
                "average": 0,
                "count": 0,
                "details": []
            },
            "top_predictions": []
        }

    # --------------------------------------------------------
    # NORMALIZE SELECTED SYMPTOMS
    # --------------------------------------------------------

    selected = []

    valid_features = set(
        FEATURE_NAMES
    )

    for symptom in selected_symptoms:

        normalized = clean_text(
            symptom
        )

        if normalized in valid_features:

            if normalized not in selected:
                selected.append(
                    normalized
                )

    if not selected:

        return {
            "disease": "Invalid Symptoms",
            "percentage": 0,
            "condition": "Unable to Predict",
            "matched": [],
            "causes": "The selected symptoms are not supported by the trained model.",
            "treatment": "Please select symptoms from the available symptom list.",
            "description": "",
            "precautions": [],
            "severity": {
                "total": 0,
                "average": 0,
                "count": 0,
                "details": []
            },
            "top_predictions": []
        }

    # --------------------------------------------------------
    # CREATE EXACT 131-FEATURE VECTOR
    # --------------------------------------------------------

    feature_vector = np.array(
        [
            1 if feature in selected
            else 0
            for feature in FEATURE_NAMES
        ],
        dtype=np.int8
    ).reshape(
        1,
        -1
    )

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    try:

        prediction = MODEL.predict(
            feature_vector
        )[0]

        disease = str(
            prediction
        )

    except Exception as error:

        print(
            "Prediction error:",
            error
        )

        return {
            "disease": "Prediction Error",
            "percentage": 0,
            "condition": "Model Error",
            "matched": [],
            "causes": str(error),
            "treatment": "Please check the model and restart the application.",
            "description": "",
            "precautions": [],
            "severity": {
                "total": 0,
                "average": 0,
                "count": 0,
                "details": []
            },
            "top_predictions": []
        }

    # --------------------------------------------------------
    # PROBABILITY
    # --------------------------------------------------------

    percentage = 0

    try:

        probabilities = MODEL.predict_proba(
            feature_vector
        )[0]

        classes = list(
            MODEL.classes_
        )

        class_index = classes.index(
            prediction
        )

        percentage = float(
            probabilities[class_index] * 100
        )

    except Exception as error:

        print(
            "Probability error:",
            error
        )

    percentage = round(
        max(
            0,
            min(
                percentage,
                100
            )
        ),
        2
    )

    # --------------------------------------------------------
    # TOP 5
    # --------------------------------------------------------

    top_predictions = get_top_predictions(
        feature_vector,
        limit=5
    )

    # --------------------------------------------------------
    # DESCRIPTION
    # --------------------------------------------------------

    description = get_disease_description(
        disease
    )

    # --------------------------------------------------------
    # PRECAUTIONS
    # --------------------------------------------------------

    precautions = get_disease_precautions(
        disease
    )

    # --------------------------------------------------------
    # SEVERITY
    # --------------------------------------------------------

    severity = calculate_symptom_severity(
        selected
    )

    # --------------------------------------------------------
    # MATCHED SYMPTOMS
    # --------------------------------------------------------

    matched = get_matched_symptoms(
        disease,
        selected
    )

    # --------------------------------------------------------
    # CONDITION
    # --------------------------------------------------------

    condition = determine_condition(
        percentage
    )

    # --------------------------------------------------------
    # BACKWARD COMPATIBILITY WITH OLD TEMPLATE
    # --------------------------------------------------------

    causes = description

    treatment = " | ".join(
        precautions
    )

    if not causes:
        causes = (
            "Disease information is not available "
            "in the current lookup data."
        )

    if not treatment:
        treatment = (
            "No precaution information is available "
            "in the current lookup data."
        )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    return {
        "disease": disease,
        "percentage": percentage,
        "condition": condition,
        "matched": matched,

        # Old template compatibility
        "causes": causes,
        "treatment": treatment,

        # New model information
        "description": description,
        "precautions": precautions,
        "severity": severity,
        "top_predictions": top_predictions,

        # Exact selected model symptoms
        "selected_symptoms": selected
    }


# ============================================================
# LOGIN HELPER
# ============================================================

def login_required():

    return (
        "user_id" in session
    )


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    if not login_required():

        return redirect(
            url_for("login")
        )

    return render_template(
        "index.html",
        user=session
    )


# ============================================================
# LOGIN
# ============================================================

@app.route(
    "/login",
    methods=[
        "GET",
        "POST"
    ]
)
def login():

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        if not email or not password:

            flash(
                "Please enter email and password.",
                "error"
            )

            return redirect(
                url_for("login")
            )

        user = authenticate_user(
            email,
            password
        )

        if user:

            session.clear()

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["user_email"] = user["email"]

            return redirect(
                url_for("home")
            )

        flash(
            "Invalid email or password.",
            "error"
        )

    return render_template(
        "login.html"
    )


# ============================================================
# SIGNUP
# ============================================================

@app.route(
    "/signup",
    methods=[
        "GET",
        "POST"
    ]
)
def signup():

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        if (
            not name
            or not email
            or not password
        ):

            flash(
                "Please fill all required fields.",
                "error"
            )

            return redirect(
                url_for("signup")
            )

        if password != confirm_password:

            flash(
                "Passwords do not match.",
                "error"
            )

            return redirect(
                url_for("signup")
            )

        if len(password) < 6:

            flash(
                "Password must contain at least 6 characters.",
                "error"
            )

            return redirect(
                url_for("signup")
            )

        success = create_user(
            name,
            email,
            password
        )

        if not success:

            flash(
                "An account with this email already exists.",
                "error"
            )

            return redirect(
                url_for("signup")
            )

        flash(
            "Account created successfully. Please sign in.",
            "success"
        )

        return redirect(
            url_for("login")
        )

    return render_template(
        "signup.html"
    )


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# ============================================================
# PREDICTION PAGE
# ============================================================

@app.route("/prediction")
def prediction():

    if not login_required():

        return redirect(
            url_for("login")
        )

    # IMPORTANT:
    # This is now the exact 131-feature model list.
    symptoms = get_model_symptoms()

    # Additional display-friendly version.
    symptom_options = [
        {
            "value": symptom,
            "label": display_symptom_name(symptom)
        }
        for symptom in symptoms
    ]

    return render_template(
        "prediction.html",
        symptoms=symptoms,
        symptom_options=symptom_options
    )


# ============================================================
# PREDICT
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    if not login_required():

        return redirect(
            url_for("login")
        )

    patient_name = request.form.get(
        "patient_name",
        ""
    ).strip()

    age = request.form.get(
        "age",
        ""
    ).strip()

    gender = request.form.get(
        "gender",
        ""
    ).strip()

    symptoms = request.form.getlist(
        "symptoms"
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if (
        not patient_name
        or not age
        or not gender
    ):

        flash(
            "Please enter patient name, age and gender.",
            "error"
        )

        return redirect(
            url_for("prediction")
        )

    if not symptoms:

        flash(
            "Please select at least one symptom.",
            "error"
        )

        return redirect(
            url_for("prediction")
        )

    try:

        age_number = int(
            age
        )

        if (
            age_number < 0
            or age_number > 130
        ):

            raise ValueError

    except ValueError:

        flash(
            "Please enter a valid age.",
            "error"
        )

        return redirect(
            url_for("prediction")
        )

    # --------------------------------------------------------
    # FILTER TO EXACT MODEL FEATURES
    # --------------------------------------------------------

    valid_features = set(
        FEATURE_NAMES
    )

    clean_symptoms = []

    for symptom in symptoms:

        normalized = clean_text(
            symptom
        )

        if (
            normalized in valid_features
            and normalized not in clean_symptoms
        ):

            clean_symptoms.append(
                normalized
            )

    if not clean_symptoms:

        flash(
            "Please select valid symptoms from the model symptom list.",
            "error"
        )

        return redirect(
            url_for("prediction")
        )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    result = predict_disease(
        clean_symptoms
    )

    # --------------------------------------------------------
    # SAVE TO DATABASE
    # --------------------------------------------------------

    try:

        # Keep database storage compatible with the existing schema.
        save_prediction(
            session["user_id"],
            patient_name,
            age_number,
            gender,
            ", ".join(clean_symptoms),
            result["disease"],
            result["percentage"],
            result["condition"],
            result["causes"],
            result["treatment"]
        )

    except Exception as error:

        print(
            "Database save error:",
            error
        )

        flash(
            "Prediction completed, but the history record could not be saved.",
            "error"
        )

    # --------------------------------------------------------
    # RESULT PAGE
    # --------------------------------------------------------

    return render_template(
        "result.html",

        patient_name=patient_name,

        age=age_number,

        gender=gender,

        symptoms=clean_symptoms,

        result=result
    )


# ============================================================
# RESULT BY ID
# ============================================================

@app.route(
    "/result/<int:prediction_id>"
)
def result_by_id(
    prediction_id
):

    if not login_required():

        return redirect(
            url_for("login")
        )

    records = get_user_predictions(
        session["user_id"]
    )

    selected = None

    for item in records:

        if item["id"] == prediction_id:

            selected = item

            break

    if selected is None:

        return redirect(
            url_for("history")
        )

    stored_symptoms = selected.get(
        "symptoms",
        ""
    )

    symptoms = [
        clean_text(item)
        for item in stored_symptoms.split(",")
        if clean_text(item)
    ]

    disease = selected.get(
        "disease",
        ""
    )

    description = get_disease_description(
        disease
    )

    precautions = get_disease_precautions(
        disease
    )

    severity = calculate_symptom_severity(
        symptoms
    )

    # Recreate model prediction if possible.
    result = predict_disease(
        symptoms
    )

    # If model prediction cannot be recreated,
    # preserve the database prediction.
    if result["disease"] in [
        "No Symptoms Selected",
        "Invalid Symptoms",
        "Model Not Available",
        "Prediction Error"
    ]:

        result = {
            "disease": disease,
            "percentage": selected.get(
                "percentage",
                0
            ),
            "condition": selected.get(
                "condition",
                ""
            ),
            "matched": symptoms,
            "causes": selected.get(
                "causes",
                description
            ),
            "treatment": selected.get(
                "treatment",
                " | ".join(precautions)
            ),
            "description": description,
            "precautions": precautions,
            "severity": severity,
            "top_predictions": [],
            "selected_symptoms": symptoms
        }

    return render_template(
        "result.html",

        patient_name=selected.get(
            "patient_name",
            ""
        ),

        age=selected.get(
            "age",
            ""
        ),

        gender=selected.get(
            "gender",
            ""
        ),

        symptoms=symptoms,

        result=result
    )


# ============================================================
# HISTORY
# ============================================================

@app.route("/history")
def history():

    if not login_required():

        return redirect(
            url_for("login")
        )

    records = get_user_predictions(
        session["user_id"]
    )

    return render_template(
        "history.html",
        records=records
    )


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/dashboard")
def dashboard():

    if not login_required():

        return redirect(
            url_for("login")
        )

    records = get_all_predictions()

    total = len(
        records
    )

    male = sum(
        1
        for record in records
        if str(
            record.get(
                "gender",
                ""
            )
        ).lower() == "male"
    )

    female = sum(
        1
        for record in records
        if str(
            record.get(
                "gender",
                ""
            )
        ).lower() == "female"
    )

    other = (
        total
        - male
        - female
    )

    healthy = sum(
        1
        for record in records
        if "no strong"
        in str(
            record.get(
                "condition",
                ""
            )
        ).lower()
    )

    risk = (
        total
        - healthy
    )

    disease_counts = {}

    for record in records:

        disease = record.get(
            "disease",
            "Unknown"
        )

        disease_counts[disease] = (
            disease_counts.get(
                disease,
                0
            ) + 1
        )

    chart_labels = list(
        disease_counts.keys()
    )[:10]

    chart_values = [
        disease_counts[label]
        for label in chart_labels
    ]

    return render_template(
        "dashboard.html",

        total=total,

        male=male,

        female=female,

        other=other,

        healthy=healthy,

        risk=risk,

        chart_labels=chart_labels,

        chart_values=chart_values
    )


# ============================================================
# ABOUT
# ============================================================

@app.route("/about")
def about():

    if not login_required():

        return redirect(
            url_for("login")
        )

    return render_template(
        "about.html"
    )


# ============================================================
# CONTACT
# ============================================================

@app.route("/contact")
def contact():

    if not login_required():

        return redirect(
            url_for("login")
        )

    return render_template(
        "contact.html"
    )


# ============================================================
# SYMPTOM API
# ============================================================

@app.route(
    "/api/symptoms"
)
def symptoms_api():

    query = request.args.get(
        "q",
        ""
    ).strip().lower()

    # IMPORTANT:
    # Never use the old dataset symptom list here.
    # Always use the exact 131 model features.
    symptoms = list(
        FEATURE_NAMES
    )

    if query:

        symptoms = [
            symptom
            for symptom in symptoms
            if query in symptom.lower()
            or query in display_symptom_name(
                symptom
            ).lower()
        ]

    return jsonify(
        [
            {
                "value": symptom,
                "label": display_symptom_name(symptom)
            }
            for symptom in symptoms
        ]
    )


# ============================================================
# MODEL INFO API
# ============================================================

@app.route("/api/model-info")
def model_info():

    return jsonify({

        "model_loaded":
            MODEL is not None,

        "model":
            type(MODEL).__name__
            if MODEL is not None
            else None,

        "features":
            len(FEATURE_NAMES),

        "diseases":
            len(DISEASE_CLASSES),

        "descriptions":
            len(DESCRIPTION_LOOKUP),

        "precautions":
            len(PRECAUTION_LOOKUP),

        "severity_entries":
            len(SEVERITY_LOOKUP)

    })


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return jsonify({

        "status": "online",

        "model_loaded":
            MODEL is not None,

        "model_type":
            type(MODEL).__name__
            if MODEL is not None
            else None,

        "symptoms":
            len(FEATURE_NAMES),

        "diseases":
            len(DISEASE_CLASSES),

        "descriptions":
            len(DESCRIPTION_LOOKUP),

        "precautions":
            len(PRECAUTION_LOOKUP),

        "severity_entries":
            len(SEVERITY_LOOKUP)

    })


# ============================================================
# APPLICATION START
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 55)
    print("HEALTHAI SERVER")
    print("=" * 55)

    print(
        "Model loaded:",
        MODEL is not None
    )

    print(
        "Model:",
        type(MODEL).__name__
        if MODEL is not None
        else "None"
    )

    print(
        "Symptoms:",
        len(FEATURE_NAMES)
    )

    print(
        "Diseases:",
        len(DISEASE_CLASSES)
    )

    print(
        "Descriptions:",
        len(DESCRIPTION_LOOKUP)
    )

    print(
        "Precautions:",
        len(PRECAUTION_LOOKUP)
    )

    print(
        "Severity entries:",
        len(SEVERITY_LOOKUP)
    )

    print(
        "\nOpen: http://127.0.0.1:5000"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )