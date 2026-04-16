import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv('ITA105_Lab_7.csv')

# ==========================================
# Bài 1: Phân tích Skewness
# ==========================================
print("--- Bài 1: Top 10 cột lệch nhất ---")
# Chỉ lấy các cột số
numeric_cols = df.select_dtypes(include=[np.number]).columns
skew_values = df[numeric_cols].skew().sort_values(ascending=False)
print(skew_values.head(10))

# Vẽ biểu đồ 3 cột lệch nhất 
top_3_skew = skew_values.index[:3]
plt.figure(figsize=(15, 5))
for i, col in enumerate(top_3_skew):
    plt.subplot(1, 3, i+1)
    sns.histplot(df[col], kde=True, color='blue')
    plt.title(f'Phân phối {col}\nSkew: {df[col].skew():.2f}')
plt.tight_layout()
plt.show()

# ==========================================
# Bài 2: Biến đổi dữ liệu
# ==========================================
print("\n--- Bài 2: Biến đổi Log, Box-Cox, Yeo-Johnson ---")

target_col = 'SalePrice'
neg_col = 'NegSkewIncome'

df['Log_SalePrice'] = np.log1p(df[target_col])

df['BoxCox_SalePrice'], _ = stats.boxcox(df[target_col])

pt = PowerTransformer(method='yeo-johnson')
df['Yeo_NegIncome'] = pt.fit_transform(df[[neg_col]])

print(f"Skew SalePrice gốc: {df[target_col].skew():.2f}")
print(f"Skew SalePrice sau Log: {df['Log_SalePrice'].skew():.2f}")
print(f"Skew SalePrice sau Box-Cox: {df['BoxCox_SalePrice'].skew():.2f}")
print(f"Skew NegIncome sau Yeo-Johnson: {df['Yeo_NegIncome'].skew():.2f}")

# ==========================================
# Bài 3: Mô hình hóa (Linear Regression)
# ==========================================
print("\n--- Bài 3: So sánh mô hình ---")

# Chuẩn bị dữ liệu 
X = df[['LotArea', 'HouseAge', 'Rooms']].fillna(0)
y = df['SalePrice']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model_a = LinearRegression()
model_a.fit(X_train, y_train)
pred_a = model_a.predict(X_test)
print(f"Dữ liệu gốc - R2: {r2_score(y_test, pred_a):.4f}")


y_train_log = np.log1p(y_train)
model_b = LinearRegression()
model_b.fit(X_train, y_train_log)
pred_b_log = model_b.predict(X_test)
pred_b = np.expm1(pred_b_log) 
print(f"Dữ liệu Log Transform - R2: {r2_score(y_test, pred_b):.4f}")

# ==========================================
# Bài 4: Insight nghiệp vụ
# ==========================================
# Vẽ so sánh trước và sau transform cho SalePrice
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df['SalePrice'], kde=True)
plt.title('Trước khi biến đổi (Raw)')

plt.subplot(1, 2, 2)
sns.histplot(df['Log_SalePrice'], kde=True, color='green')
plt.title('Sau khi biến đổi (Log)')
plt.show()




