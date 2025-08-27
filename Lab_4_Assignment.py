# ==========================================================
# Full Pipeline: Handling Missing Data, Categorical Data,
# Feature Scaling, and Feature Selection (Wine Dataset)
# ==========================================================

import pandas as pd
import numpy as np
from io import StringIO
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.base import clone
import matplotlib.pyplot as plt
from itertools import combinations

# --------------------------
# Section 1: Missing Data
# --------------------------

csv_data = '''A,B,C,D
1.0,2.0,3.0,4.0
5.0,6.0,,8.0
10.0,11.0,12.0,'''

df = pd.read_csv(StringIO(csv_data))
print("Original DataFrame:")
print(df)
print("\nMissing values per column:")
print(df.isnull().sum())

# Impute missing values using mean
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
print("\nImputed DataFrame (mean strategy):")
print(df_imputed)

# --------------------------
# Section 2: Handling Categorical Data
# --------------------------

df_cat = pd.DataFrame([
    ['green', 'M', 10.1, 'class2'],
    ['red', 'L', 13.5, 'class1'],
    ['blue', 'XL', 15.3, 'class2']
])
df_cat.columns = ['color', 'size', 'price', 'classlabel']

# Ordinal mapping
size_mapping = {'XL': 3, 'L': 2, 'M': 1, 'S': 0}
df_cat['size'] = df_cat['size'].map(size_mapping)
print("\nOrdinal mapping for size:")
print(df_cat)

# Encode class labels
class_le = LabelEncoder()
y_class = class_le.fit_transform(df_cat['classlabel'])
print("\nEncoded class labels:", y_class)
print("Inverse transform:", class_le.inverse_transform(y_class))

# One-hot encoding for 'color'
color_le = LabelEncoder()
X_color = color_le.fit_transform(df_cat['color']).reshape(-1,1)
ohe = OneHotEncoder()
X_color_1hot = ohe.fit_transform(X_color).toarray()
print("\nOne-hot encoding (color):")
print(X_color_1hot)

# Using pandas get_dummies
X_dummies = pd.get_dummies(df_cat[['price','color','size']], drop_first=True)
print("\nOne-hot encoded DataFrame with drop_first=True:")
print(X_dummies)

# --------------------------
# Section 3: Wine Dataset Partitioning
# --------------------------

df_wine = pd.read_csv(
    'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data',
    header=None
)
df_wine.columns = ['Class label', 'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash', 'Magnesium',
                   'Total phenols', 'Flavanoids', 'Nonflavanoid phenols', 'Proanthocyanins',
                   'Color intensity', 'Hue', 'OD280/OD315 of diluted wines', 'Proline']

X, y = df_wine.iloc[:,1:].values, df_wine.iloc[:,0].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1, stratify=y
)
print("\nTrain/Test split shapes:", X_train.shape, X_test.shape)

# --------------------------
# Section 4: Feature Scaling
# --------------------------

# Min-Max Normalization
mms = MinMaxScaler()
X_train_norm = mms.fit_transform(X_train)
X_test_norm = mms.transform(X_test)
print("\nFirst 2 rows after Min-Max scaling:")
print(X_train_norm[:2])

# Standardization
stdsc = StandardScaler()
X_train_std = stdsc.fit_transform(X_train)
X_test_std = stdsc.transform(X_test)
print("\nFirst 2 rows after Standardization:")
print(X_train_std[:2])

# --------------------------
# Section 5: Feature Selection
# --------------------------

# 5.1 L1 Regularization
lr = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', multi_class='ovr')
lr.fit(X_train_std, y_train)
print("\nL1 Logistic Regression coefficients:")
print(lr.coef_)
print("Training accuracy:", lr.score(X_train_std, y_train))
print("Test accuracy:", lr.score(X_test_std, y_test))

# 5.2 Sequential Backward Selection (SBS)
class SBS:
    def __init__(self, estimator, k_features, scoring='accuracy', test_size=0.25, random_state=1):
        self.scoring = scoring
        self.estimator = clone(estimator)
        self.k_features = k_features
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        X_train_sbs, X_test_sbs, y_train_sbs, y_test_sbs = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state)
        n_features = X_train_sbs.shape[1]
        self.indices_ = tuple(range(n_features))
        self.subsets_ = [self.indices_]
        self.scores_ = [self._calc_score(X_train_sbs, y_train_sbs, X_test_sbs, y_test_sbs, self.indices_)]
        
        while len(self.indices_) > self.k_features:
            scores = []
            subsets = []
            for p in combinations(self.indices_, r=len(self.indices_)-1):
                score = self._calc_score(X_train_sbs, y_train_sbs, X_test_sbs, y_test_sbs, p)
                scores.append(score)
                subsets.append(p)
            best = np.argmax(scores)
            self.indices_ = subsets[best]
            self.subsets_.append(self.indices_)
            self.scores_.append(scores[best])
        
        self.k_score_ = self.scores_[-1]
        return self

    def transform(self, X):
        return X[:, self.indices_]

    def _calc_score(self, X_train_sbs, y_train_sbs, X_test_sbs, y_test_sbs, indices):
        self.estimator.fit(X_train_sbs[:, indices], y_train_sbs)
        return self.estimator.score(X_test_sbs[:, indices], y_test_sbs)

# Apply SBS with kNN
knn = KNeighborsClassifier(n_neighbors=5)
sbs = SBS(knn, k_features=5)
sbs.fit(X_train_std, y_train)

plt.plot([len(k) for k in sbs.subsets_], sbs.scores_, marker='o')
plt.ylim([0.7, 1.02])
plt.ylabel('Accuracy')
plt.xlabel('Number of features')
plt.grid()
plt.show()

k5 = list(sbs.subsets_[-1])
sbs_features = df_wine.columns[1:][k5]
print("\nTop features from SBS:", list(sbs_features))
knn.fit(X_train_std[:, k5], y_train)
print("Test accuracy with SBS-selected features:", knn.score(X_test_std[:, k5], y_test))

# 5.3 Random Forest Feature Importance
forest = RandomForestClassifier(n_estimators=500, random_state=1)
forest.fit(X_train, y_train)
importances = forest.feature_importances_
indices = np.argsort(importances)[::-1]
feat_labels = df_wine.columns[1:]

for f in range(X_train.shape[1]):
    print("%2d) %-30s %f" % (f+1, feat_labels[indices[f]], importances[indices[f]]))

plt.title('Random Forest Feature Importance')
plt.bar(range(X_train.shape[1]), importances[indices], align='center')
plt.xticks(range(X_train.shape[1]), feat_labels[indices], rotation=90)
plt.xlim([-1, X_train.shape[1]])
plt.tight_layout()
plt.show()

# Select top features with threshold
sfm = SelectFromModel(forest, threshold=0.1, prefit=True)
X_train_sfm = sfm.transform(X_train)
X_test_sfm = sfm.transform(X_test)
selected_indices_rf = sfm.get_support(indices=True)
rf_features = feat_labels[selected_indices_rf]
print("\nTop features from RF (threshold=0.1):", list(rf_features))

# Train kNN on RF-selected features
knn.fit(X_train_sfm, y_train)
print("Test accuracy with RF-selected features:", knn.score(X_test_sfm, y_test))

# Compare RF vs SBS features
print("Features in both SBS and RF:", list(set(sbs_features) & set(rf_features)))
