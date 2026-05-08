# Employee Attrition Prediction Model

A machine learning project to predict employee attrition using logistic regression. This project analyzes employee data and builds a classification model to identify which employees are likely to leave the company.

## Project Overview

This project performs:
- **Exploratory Data Analysis (EDA)** - Visualizing attrition patterns across various employee attributes
- **Data Preprocessing** - Cleaning, encoding, and scaling data
- **Model Training** - Building a logistic regression classifier
- **Model Evaluation** - Assessing accuracy, precision, recall, and generating confusion matrix
- **Feature Importance Analysis** - Identifying key factors affecting attrition
- **Model Persistence** - Saving and loading the trained model

## Dataset

The project uses `watson_healthcare_modified.csv` containing:
- **Employee Information**: Age, Years at Company, Department, Job Role
- **Target Variable**: Attrition (Yes/No)
- **Features**: Monthly Income, Work-Life Balance, Overtime
- **Administrative Fields**: EmployeeID, EmployeeCount, Over18, StandardHours

## Project Structure

```
emp_at/
├── Emp_healthcare.ipynb              # Main Jupyter notebook
├── watson_healthcare_modified.csv    # Sample dataset
├── attrition_model.pkl               # Trained model (generated after running)
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
└── .gitignore                        # Git ignore file
```

## Installation

1. Clone or download the project
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Jupyter Notebook

1. Start Jupyter:
   ```bash
   jupyter notebook
   ```

2. Open `Emp_healthcare.ipynb`

3. Run all cells to:
   - Load and explore the data
   - Train the logistic regression model
   - Evaluate model performance
   - Generate visualizations
   - Save the trained model as `attrition_model.pkl`

### Making Predictions

After training, load and use the saved model:

```python
import joblib
import pandas as pd

# Load the model
model = joblib.load("attrition_model.pkl")

# Prepare new employee data (must match training format)
new_employee = X_test.iloc[[0]]  # Get a sample

# Make prediction
prediction = model.predict(new_employee)
print(prediction)  # 0 = No Attrition, 1 = Attrition
```

## Notebook Sections

1. **Imports** - Load required libraries
2. **Data Loading** - Read CSV file
3. **Data Cleaning** - Remove unnecessary columns and duplicates
4. **Exploratory Data Analysis** - Visualize attrition patterns
5. **Data Preprocessing** - Encode categorical variables, scale features
6. **Model Training** - Train logistic regression classifier
7. **Model Evaluation** - Calculate accuracy, classification report, confusion matrix
8. **Feature Importance** - Analyze and visualize important features
9. **Model Persistence** - Save and load trained model

## Model Performance Metrics

The notebook generates:
- **Accuracy Score** - Overall model accuracy on test set
- **Classification Report** - Precision, recall, F1-score per class
- **Confusion Matrix** - True positives, true negatives, false positives, false negatives
- **Feature Importance** - Top 10 most influential features

## Requirements

- Python 3.8+
- See `requirements.txt` for package versions

## Key Libraries

- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **scikit-learn** - Machine learning algorithms
- **joblib** - Model serialization

## Output Files

After running the notebook:
- `attrition_model.pkl` - Serialized trained model
- Generated visualizations (displayed in notebook)

## Tips

- Ensure `watson_healthcare_modified.csv` is in the same directory as the notebook
- The model is saved as `attrition_model.pkl` by default
- Use relative paths when loading data and models
- The model expects the same feature format as the training data

## Future Enhancements

- Try other algorithms (Random Forest, Gradient Boosting, Neural Networks)
- Hyperparameter tuning
- Cross-validation
- Feature engineering
- Handle class imbalance with SMOTE
- Deploy model as a web service

## License

This project is for educational purposes.

## Author

Data Science Project - Employee Attrition Prediction
