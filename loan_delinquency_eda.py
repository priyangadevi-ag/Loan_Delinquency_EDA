import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: EDA 
df = pd.read_excel("D:\\AG\\Internship-task\\Delinquency_prediction_dataset.xlsx")
print(df.head())
print("Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
df.describe()

# Step 2: Handle missing values
df['Income'].fillna(df['Income'].median(), inplace=True)
df['Credit_Score'].fillna(df['Credit_Score'].median(), inplace=True)
df['Loan_Balance'].fillna(df['Loan_Balance'].median(), inplace=True)

# ✅ Verify again and print results
print("\nMissing Values (after filling):\n", df.isnull().sum())

print("Median Income:", df['Income'].median())
print("Median Credit Score:", df['Credit_Score'].median())
print("Median Loan Balance:", df['Loan_Balance'].median())

# Income distribution
sns.histplot(df['Income'], kde=True)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.show()

#Credit score distribution
sns.histplot(df['Credit_Score'], kde=True)
plt.title("Credit Score Distribution")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.show()

# Loan Balance distribution
sns.histplot(df['Loan_Balance'], kde=True)
plt.title("Loan Balance Distribution")
plt.xlabel("Loan Balance")
plt.ylabel("Frequency")
plt.show()

# Step 3: Detect patterns and risk indicatorsimport seaborn as sns


# 1. Correlation Heatmap of numeric features
plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# 2. Group means for financial & behavioral features
selected_columns = ['Credit_Score', 'Income', 'Loan_Balance', 'Credit_Utilization', 'Debt_to_Income_Ratio', 'Missed_Payments']
grouped_means = df.groupby('Delinquent_Account')[selected_columns].mean()
print("\nGrouped Means by Delinquent_Account:\n", grouped_means)

# 3. Distribution boxplot for Credit Score vs Delinquency
sns.boxplot(x='Delinquent_Account', y='Credit_Score', data=df)
plt.title("Credit Score vs. Delinquent Account")
plt.show()

# 4. Delinquent_Account value counts
print("\nDelinquency Class Distribution:\n", df['Delinquent_Account'].value_counts())
