# Skin Lesion Classifier

## Project Overview

Skin Lesion Classifier is a Deep Learning-based image classification project that identifies seven categories of skin lesions from dermoscopic images using Convolutional Neural Networks (CNN) and ResNet50 transfer learning.

## Dataset

This project uses the HAM10000 dataset, containing approximately 10,015 dermoscopic images across seven categories.

Dataset: [HAM10000 – Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)

## Skin Lesion Categories

1. Melanoma (MEL)
2. Melanocytic Nevus (NV)
3. Basal Cell Carcinoma (BCC)
4. Actinic Keratosis (AKIEC)
5. Benign Keratosis (BKL)
6. Dermatofibroma (DF)
7. Vascular Lesion (VASC)

## Technologies Used

- Python
- TensorFlow and Keras
- CNN
- ResNet50
- OpenCV
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Flask

## Project Features

- Image preprocessing and hair removal
- Color normalization
- Data augmentation
- Class imbalance handling
- Baseline CNN classification
- ResNet50 transfer learning and fine-tuning
- Model evaluation and confusion matrix
- Grad-CAM visualization
- Single-image prediction
- Batch-image prediction
- Downloadable screening report

## Project Structure

- `src/` – Python source code
- `templates/` – Flask HTML templates
- `static/` – CSS and other web assets
- `models/` – Trained model files
- `outputs/` – Training graphs and evaluation results
- `reports/` – Project reports
- `app.py` – Flask application
- `requirements.txt` – Python dependencies

## Installation and Execution

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Download the HAM10000 dataset from the official source and organize it according to the project configuration.
5. Place the trained model in the required models directory.
6. Run the Flask application:

```bash
python app.py
```

7. Open the local URL displayed in the terminal.

## Disclaimer

This project is developed for educational and research purposes only. Its predictions are not medical diagnoses and should not replace professional medical advice.