import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

data = pd.read_csv(r"used_cars_ml_project.csv")
data = data[data['price']>=0]
data = data[data['mileage_km']>=0]
print(data.isna().sum())
data_for_graph = data.dropna(subset=['horsepower','previous_owners','fuel_type','condition','previous_owners'])
corr = data_for_graph.corr(numeric_only=True)
data.info()

x = data.drop(columns='price')
y = data['price']
num_column = ['age_years','mileage_km','engine_liters','horsepower','previous_owners']
cat_column = ['brand','fuel_type','transmission','condition','region']

figure, ax = plt.subplots(1,2,figsize = (12,10))
ax[0].hist(data['price'],bins=30)
image = ax[1].imshow(corr,cmap='coolwarm',vmin=-1,vmax=1)
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        ax[1].text(i,j,f'{corr.iloc[i, j]:.2f}',ha='center',va = 'center')
# plt.show()

train_x,test_x,train_y,test_y = train_test_split(x,y,test_size=0.2,random_state=42)
num_pipeline = Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
    ('stand',StandardScaler())
])
cat_pipeline = Pipeline([
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_column),
    ('cat', cat_pipeline,cat_column)
])
model_linear = Pipeline([
    ('preprocessor',preprocessor),
    ('classifier',LinearRegression(n_jobs=-1))
])
model_forest = Pipeline([
    ('preprocessor',preprocessor),
    ('classifier',RandomForestRegressor(max_depth=15,n_estimators=100))
])
model_tree = Pipeline([
    ('preprocessor',preprocessor),
    ('classifier', DecisionTreeRegressor(max_depth=15))
])
model_linear.fit(train_x,train_y)
model_forest.fit(train_x,train_y)
model_tree.fit(train_x,train_y)
for model in [model_linear,model_forest,model_tree]:
    predict = model.predict(test_x)
    mae = mean_absolute_error(test_y,predict)
    root_mse = root_mean_squared_error(test_y,predict)
    r2 = r2_score(test_y,predict)
    print(mae,root_mse,r2)
# 2447.7310973551344 3294.756485816906 0.6989090603023311 model_linear
# 1767.0247168337833 2410.81054782744 0.8387954818458031 model_forest
# 2555.0212757830404 3533.2657918718096 0.6537389342842803 model_tree
grid_par_forest = {
    'classifier__n_estimators':[20,30,100],
    'classifier__max_depth':[10,15,20],
    'classifier__min_samples_split':[2,3,4],
    'classifier__min_samples_leaf':[1,2,3]
}
grid_forest = GridSearchCV(model_forest,n_jobs=-1,param_grid=grid_par_forest,scoring='r2')
grid_forest.fit(train_x,train_y)
print(grid_forest.best_params_)
print(grid_forest.best_score_)
# {'classifier__max_depth': 20, 'classifier__min_samples_leaf': 3, 'classifier__min_samples_split': 3, 'classifier__n_estimators': 30}
# 0.7302951688147241

best_model_forest = grid_forest.best_estimator_
predict_best_forest = best_model_forest.predict(test_x)
print(mean_absolute_error(test_y,predict_best_forest),r2_score(test_y,predict_best_forest))
#1784.6483431783265 0.8395927905624925

grid_par_tree = {
    'classifier__max_depth':[6,10,15],
    'classifier__min_samples_split':[4,5,6],
    'classifier__min_samples_leaf':[1,2,3]
}
grid_tree = GridSearchCV(model_tree,n_jobs=-1,param_grid=grid_par_tree,scoring='r2')
grid_tree.fit(train_x,train_y)
print(grid_tree.best_params_)
print(grid_tree.best_score_)
# {'classifier__max_depth': 6, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5}
# 0.6062502644378787
best_model_tree = grid_tree.best_estimator_
predict_best_tree = best_model_tree.predict(test_x)
print(mean_absolute_error(test_y,predict_best_tree),r2_score(test_y,predict_best_tree))\
# 2091.9900819778118 0.7340720448421927

predict_forest = best_model_forest.predict(test_x)
plt.scatter(predict_forest,test_y-predict_forest)
plt.ticklabel_format(style='plain', axis='both')   # 'x', 'y' или 'both'
plt.axhline(0, color='red')
plt.xlabel('Predicted price')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.grid()
# plt.show()

joblib.dump(best_model_forest,'models/random_forest.pkl')





