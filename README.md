Asteroid Hazard Prediction

Predict whether Near-Earth Objects (asteroids) are hazardous using machine learning. This project uses XGBoost to classify asteroids based on size, velocity, and other orbital features.

Project Structure:
Asteroids Hazardous Prediction/
├── data/
│   ├── neo_v2.csv         # Training dataset (full)
│   └── neo_v2_new.csv     # Sample new data for prediction
├── model/
│   ├── optimized_asteroid_model.pkl
│   ├── scaler.pkl
│   └── best_threshold.pkl
├── src/
│   ├── train_model.py     # Script to train and save model
│   └── predict.py         # Script to predict on new data
├── requirements.txt
└── README.md

Installation

1.Clone the repository:
git clone https://github.com/UrvashiPandey14/asteroid-hazard-prediction.git
cd asteroid-hazard-prediction

2. Create a virtual environment (optional but recommended):
3. Install dependencies:
pip install -r requirements.txt

Training the Model
1.Place your training CSV in the data/ folder (neo_v2.csv).
2.Run the training script:
python src/train_model.py

This will:

Load the training data
Perform feature engineering
Scale features
Apply SMOTE to balance classes
Train XGBoost model
Save the model, scaler, and optimal threshold in the model/ folder

Predicting on New Data
1.Place your new asteroid data CSV in data/, e.g., neo_v2_new.csv.
2.Run the prediction script:
python src/predict.py

This will:
Load the saved model, scaler, and threshold
Preprocess and scale the new data
Predict whether each asteroid is hazardous
Save predictions to data/neo_v2_predictions.csv

Output columns:

Column	           Description
hazardous_pred	   0 = Safe, 1 = Hazardous
hazardous_prob	   Model probability for being hazardous

Notes

Both CSVs (neo_v2.csv and neo_v2_new.csv) must have the same feature columns:
id, est_diameter_min, est_diameter_max, relative_velocity, miss_distance, absolute_magnitude

-The training dataset may include the hazardous column; new data for prediction should not include it.
-If the datasets are large, you can include only a sample CSV for demonstration on GitHub.

Dependencies
Python 3.8+
pandas
numpy
scikit-learn
xgboost
joblib

All dependencies are listed in requirements.txt.

License

This project is open-source and free to use for educational and research purposes.

