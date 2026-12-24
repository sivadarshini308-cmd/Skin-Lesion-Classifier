import joblib
from src.config import CLASS_CODES, MODEL_DIR
from src.preprocessing import preprocess_image

# The function is saved as a reference, so keep src/preprocessing.py with the project
joblib.dump({"preprocess": preprocess_image, "classes": CLASS_CODES,
             "model_file": "resnet50_finetuned.keras"},
            f"{MODEL_DIR}/preprocessing_pipeline.joblib")
print("Pipeline saved")