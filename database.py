
import os
from datetime import datetime

from dotenv import load_dotenv
from pymongo import MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError
from werkzeug.security import generate_password_hash, check_password_hash


# Load environment variables from .env
load_dotenv()


# MongoDB Atlas configuration
MONGO_URI = os.getenv("MONGO_URI")
DATABASE_NAME = "healthcare_db"

if not MONGO_URI:
    raise ValueError(
        "MONGO_URI not found. Please configure it in your .env file."
    )

client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=10000
)

db = client[DATABASE_NAME]

# MongoDB collections
users_collection = db["users"]
predictions_collection = db["predictions"]
counters_collection = db["counters"]


# Initialize database and indexes
def init_database():
    client.admin.command("ping")

    users_collection.create_index("email", unique=True)

    predictions_collection.create_index(
        [("user_id", 1), ("created_at", -1)]
    )

    predictions_collection.create_index("created_at")

    counters_collection.update_one(
        {"_id": "prediction_id"},
        {"$setOnInsert": {"sequence_value": 0}},
        upsert=True
    )

    print("MongoDB Atlas connection successful.")
    print(f"Database: {DATABASE_NAME}")
    print("Collections ready: users, predictions, counters")


# Generate sequential prediction IDs
def get_next_prediction_id():
    result = counters_collection.find_one_and_update(
        {"_id": "prediction_id"},
        {"$inc": {"sequence_value": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER
    )

    return result["sequence_value"]


# Create a new user
def create_user(name, email, password):
    try:
        hashed_password = generate_password_hash(password)

        user = {
            "name": name,
            "email": email,
            "password": hashed_password,
            "created_at": datetime.utcnow()
        }

        users_collection.insert_one(user)

        return True

    except DuplicateKeyError:
        return False


# Authenticate user login
def authenticate_user(email, password):
    user = users_collection.find_one({"email": email})

    if not user:
        return None

    if check_password_hash(user["password"], password):
        return {
            "id": str(user["_id"]),
            "name": user["name"],
            "email": user["email"],
            "password": user["password"],
            "created_at": user.get("created_at")
        }

    return None


# Save disease prediction
def save_prediction(
    user_id,
    patient_name,
    age,
    gender,
    symptoms,
    disease,
    percentage,
    condition,
    causes,
    treatment
):
    prediction_id = get_next_prediction_id()

    prediction = {
        "id": prediction_id,
        "user_id": user_id,
        "patient_name": patient_name,
        "age": int(age),
        "gender": gender,
        "symptoms": symptoms,
        "disease": disease,
        "percentage": float(percentage),
        "condition": condition,
        "causes": causes,
        "treatment": treatment,
        "created_at": datetime.utcnow()
    }

    predictions_collection.insert_one(prediction)

    return prediction_id


# Get predictions for a particular user
def get_user_predictions(user_id):
    predictions = predictions_collection.find(
        {"user_id": user_id}
    ).sort("created_at", -1)

    results = []

    for prediction in predictions:
        prediction.pop("_id", None)
        results.append(prediction)

    return results


# Get all predictions (admin dashboard)
def get_all_predictions():
    predictions = predictions_collection.find().sort(
        "created_at", -1
    )

    results = []

    for prediction in predictions:
        prediction.pop("_id", None)
        results.append(prediction)

    return results
