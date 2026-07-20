# 🏠 House Price Prediction using Machine Learning

## 📌 Overview

This project predicts house prices using Machine Learning regression algorithms. Three different regression models were trained and compared to determine the best-performing model.

---

## 📂 Dataset

- **Dataset:** Ames Housing Dataset (`train.csv`)
- **Target Variable:** `SalePrice`

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn

---

## 📊 Data Preprocessing

- Handled missing values
- Label Encoding for categorical features
- Selected important features
- Train-Test Split (80:20)

---

## 🤖 Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

---

## 📈 Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## 🔍 Model Optimization

- 5-Fold Cross Validation
- GridSearchCV for Hyperparameter Tuning
- Feature Importance Analysis

---

## 🏆 Results

| Model Name |            | R² Score |
| Linear Regression       | **0.8465** |
| Decision Tree Regressor | **0.7501** |
| Random Forest Regressor | **0.9005** |

### Best Model

**Random Forest Regressor**

- **R² Score:** 0.9005
- **Cross Validation Score:** 0.8437

---

## ⭐ Top Important Features

- OverallQual
- GrLivArea
- TotalBsmtSF
- BsmtFinSF1
- GarageArea

---

## 🚀 Future Improvements

- Perform additional feature engineering
- Experiment with XGBoost and Gradient Boosting
- Deploy the model as a web application using Flask or Streamlit

---

## 👨‍💻 Author

**Mouli Chebrolu**