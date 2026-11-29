# Heart Disease Prediction

AI-assisted educational portfolio starter using Python and scikit-learn. Not a clinical tool. No original dataset or measured accuracy is included; review and test before describing as independently developed.

## Setup
Python 3.10+. Install `python -m pip install -r requirements.txt`. Supply a legally obtained heart disease CSV with numeric features and a binary `target` column (0/1). Run `python train.py path/to/heart.csv`. The script uses a stratified holdout, fits preprocessing only on training data, and reports accuracy, classification report and confusion matrix for Logistic Regression, Random Forest and SVM. Results depend on dataset quality and are not evidence of clinical validity. Never commit patient records.
