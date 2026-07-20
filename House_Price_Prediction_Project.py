import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score)
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV

df = pd.read_csv("train.csv");

#print(df.columns);
mean1=df["LotFrontage"].mean();
df["LotFrontage"]=df["LotFrontage"].fillna(mean1);

mean2=df["MasVnrArea"].mean();
df["MasVnrArea"]=df["MasVnrArea"].fillna(mean2);

mean3=df["GarageYrBlt"].mean();
df["GarageYrBlt"]=df["GarageYrBlt"].fillna(mean3);

encoder=LabelEncoder();

df["MSZoning"]=encoder.fit_transform(df["MSZoning"].astype(str));
df["Street"]=encoder.fit_transform(df["Street"].astype(str));
df["LotShape"]=encoder.fit_transform(df["LotShape"]);
df["LandContour"]=encoder.fit_transform(df["LandContour"]);
df["Neighborhood"]=encoder.fit_transform(df["Neighborhood"]);
df["ExterQual"]=encoder.fit_transform(df["ExterQual"]);
df["BsmtQual"]=encoder.fit_transform(df["BsmtQual"].astype(str));
df["KitchenQual"]=encoder.fit_transform(df["KitchenQual"]);
df["GarageType"]=encoder.fit_transform(df["GarageType"]);
df["GarageFinish"]=encoder.fit_transform(df["GarageFinish"]);
df["SaleType"]=encoder.fit_transform(df["SaleType"]);
df["SaleCondition"]=encoder.fit_transform(df["SaleCondition"]);

missing = df.isnull().sum();

#print(missing[missing>0]);
X = df[[
    "MSSubClass",
    "MSZoning",
    "LotFrontage",
    "LotArea",
    "Street",
    "LotShape",
    "LandContour",
    "Neighborhood",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "ExterQual",
    "BsmtQual",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GrLivArea",
    "BsmtFullBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenQual",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageType",
    "GarageYrBlt",
    "GarageFinish",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "MoSold",
    "YrSold",
    "SaleType",
    "SaleCondition"
]]

y= df["SalePrice"];

X_train , X_test , y_train , y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model1=LinearRegression();
model1.fit(X_train,y_train);

model2=DecisionTreeRegressor(random_state=42);
model2.fit(X_train,y_train);

model3=RandomForestRegressor(random_state=42);
model3.fit(X_train,y_train);

prediction1 = model1.predict(X_test);

print("Predicted values by Linear Regression model : " , prediction1);
print("True values by Linear Regression model : " , y_test );

mae1 = mean_absolute_error(y_test , prediction1 );
mse1 = mean_squared_error(y_test , prediction1 );
rmse1 = root_mean_squared_error(y_test , prediction1 );
r2score1 = r2_score(y_test , prediction1 );

print("Mean Absolute Error of Linear Regression model : " , mae1 );
print("Mean Squared Error of Linear Regression model : " , mse1 );
print("Root Mean Squared Error of Linear Regression model : " , rmse1 );
print("R square Score of Linear Regression model : " , r2score1 );

prediction2 = model2.predict(X_test);

print("Predicted values by Decision Tree Regressor: " , prediction2);
print("True values by Decision Tree Regressor: " , y_test );

mae2 = mean_absolute_error(y_test , prediction2 );
mse2 = mean_squared_error(y_test , prediction2 );
rmse2 = root_mean_squared_error(y_test , prediction2 );
r2score2 = r2_score(y_test , prediction2 );

print("Mean Absolute Error of Decision Tree Regressor : " , mae2 );
print("Mean Squared Error of Decision Tree Regressor : " , mse2 );
print("Root Mean Squared Error of Decision Tree Regressor : " , rmse2 );
print("R square Score of Decision Tree Regressor : " , r2score2 );

prediction3 = model3.predict(X_test);

print("Predicted values by Random Forest Regressor : " , prediction3);
print("True values by Random Forest Regressor: " , y_test ) 

mae3 = mean_absolute_error(y_test , prediction3 );
mse3 = mean_squared_error(y_test , prediction3 );
rmse3 = root_mean_squared_error(y_test , prediction3 );
r2score3 = r2_score(y_test , prediction3 );

print("Mean Absolute Error of Random Forest Regressor : " , mae3 );
print("Mean Squared Error of Random Forest Regressor : " , mse3 );
print("Root Mean Squared Error of Random Forest Regressor : " , rmse3 );
print("R square Score of Random Forest Regressor : " , r2score3 );

if r2score1 > r2score2 and r2score1 > r2score3:
    print("Linear Regression is the best model.");

elif r2score2 > r2score1 and r2score2 > r2score3:
    print("Decision Tree Regressor is the best model.");
else :
    print("Random Forest Regressor is the best model.");

scores = cross_val_score(
    model3,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

average_scores=scores.mean();
print("Scores : " , scores);
print("Average Scores : " , average_scores );

parameters={
    "n_estimators":[50,100],
    "max_depth":[10,20],
    "min_samples_split":[2,5],
    "min_samples_leaf":[1,2]
}
grid = GridSearchCV(
    estimator=model3,
    param_grid=parameters,
    cv=5,
    scoring="r2",
)

grid.fit(X_train,y_train);

print("Best Cross Validation R2 score : " , grid.best_score_);
print("Best Model : " , grid.best_estimator_);

best_model = grid.best_estimator_;

importance = pd.DataFrame ({
    "Feature" : X.columns,
    "Importance" : best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)
