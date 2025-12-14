#Step 1:Importing the necessary packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix

#Step 2:Loading the Dataset
df = pd.read_csv('/content/crop_yield.csv')
#Step 3:Using all the basic functions to the dataset
df.head(5)

df['Season'].unique()

df.shape

#Step 5:Data Preprocessing
df=df[df['Crop_Year']!=2020]

df['Season'] = df['Season'].str.strip()

df['Fertilizer'] = df['Fertilizer'].apply(lambda x: x/1000)
df['Fertilizer'] = df['Fertilizer'].apply(lambda x: np.round(x,3))

df['Pesticide'] = df['Pesticide'].apply(lambda x: x/1000)
df['Pesticide'] = df['Pesticide'].apply(lambda x: np.round(x,3))

df['Input_Per_Unit_Area'] = (df['Fertilizer'] + df['Pesticide']) / df['Area']

df.drop(119, inplace=True)

df.drop(columns=['Fertilizer','Pesticide'], inplace=True)

bins = [1990, 2000, 2010, 2020]
labels = ['90s', '2000s', '2010s']
df['Year_Interval'] = pd.cut(df['Crop_Year'], bins=bins, labels=labels)

df.drop(columns=['Crop_Year'],inplace=True)

df.columns

df.info()

df.describe()

df['Year_Interval'].unique()

#Step 6:Categorizing the Datas
num_col = ['Area','Production','Annual_Rainfall']
ordinal_col = ['Season','Year_Interval']
nominal_col = ['Crop','State']
season_order = ['Winter','Summer','Autumn','Rabi','Kharif','Whole Year']
year_order = ['90s','2000s','2010s']

df['Season'].unique()

#Step 7:Univariate Analysis
if df['Annual_Rainfall'].dtype in ['int64', 'float64']:
        plt.figure(figsize=(8, 6))
        sns.histplot(df['Annual_Rainfall'], kde=True)
        plt.title(f"Distribution of {'Annual_Rainfall'}")
        plt.xlabel("Annual_Rainfall")
        plt.ylabel("Frequency")
        plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(y=df['Yield'])
plt.title('Box Plot of Crop Yield')
plt.ylabel('Yield (Tons/Hectare)')
plt.show()

#Bi variate Analysis
for feature in ['Area', 'Production', 'Annual_Rainfall']:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=feature, y='Yield', data=df)
    plt.title(f'Relationship between {feature} and Yield')
    plt.xlabel(feature)
    plt.ylabel('Yield (Tons/Hectare)')
    plt.show()

for feature in ['Season', 'Crop', 'State', 'Year_Interval']:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=feature, y='Yield', data=df)
    plt.title(f'Yield by {feature}')
    plt.xlabel(feature)
    plt.ylabel('Yield (Tons/Hectare)')
    plt.xticks(rotation=45, ha='right')
    plt.show()
#Correlation_matrix
    
numerical_features = ['Area', 'Production', 'Annual_Rainfall', 'Yield']
correlation_matrix = df[numerical_features].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix of Numerical Features')
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(10, 6))
sns.countplot(x='Crop', data=df)
plt.title('Bar Graph of Crop Distribution')
plt.xlabel('Crop')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

crop_counts = df['Crop'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(crop_counts, labels=crop_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Pie Chart of Crop Distribution')
plt.show()

#Random Forest Regressor
X = df.drop(columns=['Yield'])
y = df[['Yield']]

categorical_features = ['Crop', 'State']
ordinal_features = ['Season', 'Year_Interval']
numerical_features = ['Area', 'Production', 'Annual_Rainfall', 'Input_Per_Unit_Area']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        ('ord', OrdinalEncoder(categories=[season_order, year_order]), ordinal_features)
    ])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train.values.ravel())

y_pred_rf = pipeline.predict(X_test)

mse = mean_squared_error(y_test, y_pred_rf)
r2 = r2_score(y_test, y_pred_rf)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_rf, alpha=0.5)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Actual vs. Predicted Yield")
plt.grid(True)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.show()

#Confusion Matrix
low_threshold = df['Yield'].quantile(0.33)
high_threshold = df['Yield'].quantile(0.67)

y_test_cat = pd.cut(y_test['Yield'], bins=[-float('inf'), low_threshold, high_threshold, float('inf')],
                    labels=['Low', 'Medium', 'High'])
y_pred_cat = pd.cut(y_pred_rf, bins=[-float('inf'), low_threshold, high_threshold, float('inf')],
                    labels=['Low', 'Medium', 'High'])
cm = confusion_matrix(y_test_cat, y_pred_cat)
print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, cmap='Blues', fmt='g',
            xticklabels=['Low', 'Medium', 'High'],
            yticklabels=['Low', 'Medium', 'High'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix for Crop Yield Prediction')
plt.show()

#APPLYING LINEAR REGRESSION ALGORITHM
X = df.drop(columns=['Yield'])
y = df[['Yield']]

categorical_features = ['Crop', 'State']
ordinal_features = ['Season', 'Year_Interval']
numerical_features = ['Area', 'Production', 'Annual_Rainfall', 'Input_Per_Unit_Area']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        ('ord', OrdinalEncoder(categories=[season_order, year_order]), ordinal_features)
    ])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression()),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)

lr_model = pipeline.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred_lr)
r2 = r2_score(y_test, y_pred_lr)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

#BAR GRAPH TO PLOT THE DIFFERENCE BETWEEN THE TWO ALGORITHMS
rf_r2 = r2_score(y_test, y_pred_rf)
lr_r2 = r2_score(y_test, y_pred_lr)
models = ['Random Forest', 'Linear Regression']
r2_values = [rf_r2, lr_r2]

plt.figure(figsize=(8, 6))
plt.bar(models, r2_values, color=['blue', 'orange'])
plt.title('Comparison of R-squared for Random Forest and Linear Regression')
plt.ylabel('R-squared')
plt.ylim(0, 1)
plt.show()

#Scatter plot with color coding
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Area', y='Yield', hue='Season', data=df)  # Color by 'Season'
plt.title('Scatter Plot with Color Coding by Season')
plt.xlabel('Area')
plt.ylabel('Yield')
plt.show()

#Applying countplot
plt.figure(figsize=(10,6))
sns.countplot(y='Season', data=df,color='r')
plt.title('Horizontal Bar Graph of Crop Distribution')
plt.ylabel('Season')
plt.xlabel('Count')
plt.tight_layout()
plt.show()

#Step 8:Predicting the Yield
def predict_yield(new_data):
    predictions = pipeline.predict(new_data)
    return np.clip(predictions, 0, None)

def get_user_input():
    area = float(input("Enter Area: "))
    production = float(input("Enter Production: "))
    annual_rainfall = float(input("Enter Annual Rainfall: "))
    input_per_unit_area = float(input("Enter Input Per Unit Area: "))
    season = input("Enter Season (Winter, Summer, Autumn, Rabi, Kharif, Whole Year): ")
    crop = input("Enter Crop: ")
    state = input("Enter State: ")
    year_interval = input("Enter Year Interval (90s, 2000s, 2010s): ")


    new_data = pd.DataFrame({
        'Area': [area],
        'Production': [production],
        'Annual_Rainfall': [annual_rainfall],
        'Input_Per_Unit_Area': [input_per_unit_area],
        'Season': [season],
        'Crop': [crop],
        'State': [state],
        'Year_Interval': [year_interval]
    })
    return new_data

user_data = get_user_input()
predicted_yield = predict_yield(user_data)
print("Predicted Yield:", predicted_yield[0])
