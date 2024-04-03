# §4: Classification

### Purpose and Motivation

Classification is a valuable machine learning tool in business and marketing as it helps identify patterns and make predictions based on data. It involves categorizing data into distinct groups based on their characteristics, allowing businesses to make informed decisions and tailor their marketing strategies to specific audiences. On the other hand, clustering is a technique used to group similar data points into clusters based on their similarities, without any prior knowledge of the group labels. This method helps in identifying underlying structures within data and finding hidden patterns, making it useful for market segmentation and identifying customer behavior. In this section, the author implements classification methods using a Marketing Targets Banking Dataset, selecting the dependent variable "y" and reducing the dataset to avoid too many fields for analysis once dummy variables are implemented.

### Data
Source:	https://www.kaggle.com/prakharrathi25/banking-dataset-marketing-targets


```python
import pandas as pd
import numpy as np
import warnings #These two lines will ignore the warning messages
warnings.simplefilter("ignore")  

data0=pd.read_csv('Banking-Dataset-Marketing-Targets_test.csv', sep=';').dropna()

data0.head().transpose() # In order to show all the columns, you can use transpose()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>0</th>
      <th>1</th>
      <th>2</th>
      <th>3</th>
      <th>4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>age</th>
      <td>30</td>
      <td>33</td>
      <td>35</td>
      <td>30</td>
      <td>59</td>
    </tr>
    <tr>
      <th>job</th>
      <td>unemployed</td>
      <td>services</td>
      <td>management</td>
      <td>management</td>
      <td>blue-collar</td>
    </tr>
    <tr>
      <th>marital</th>
      <td>married</td>
      <td>married</td>
      <td>single</td>
      <td>married</td>
      <td>married</td>
    </tr>
    <tr>
      <th>education</th>
      <td>primary</td>
      <td>secondary</td>
      <td>tertiary</td>
      <td>tertiary</td>
      <td>secondary</td>
    </tr>
    <tr>
      <th>default</th>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
    </tr>
    <tr>
      <th>balance</th>
      <td>1787</td>
      <td>4789</td>
      <td>1350</td>
      <td>1476</td>
      <td>0</td>
    </tr>
    <tr>
      <th>housing</th>
      <td>no</td>
      <td>yes</td>
      <td>yes</td>
      <td>yes</td>
      <td>yes</td>
    </tr>
    <tr>
      <th>loan</th>
      <td>no</td>
      <td>yes</td>
      <td>no</td>
      <td>yes</td>
      <td>no</td>
    </tr>
    <tr>
      <th>contact</th>
      <td>cellular</td>
      <td>cellular</td>
      <td>cellular</td>
      <td>unknown</td>
      <td>unknown</td>
    </tr>
    <tr>
      <th>day</th>
      <td>19</td>
      <td>11</td>
      <td>16</td>
      <td>3</td>
      <td>5</td>
    </tr>
    <tr>
      <th>month</th>
      <td>oct</td>
      <td>may</td>
      <td>apr</td>
      <td>jun</td>
      <td>may</td>
    </tr>
    <tr>
      <th>duration</th>
      <td>79</td>
      <td>220</td>
      <td>185</td>
      <td>199</td>
      <td>226</td>
    </tr>
    <tr>
      <th>campaign</th>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>4</td>
      <td>1</td>
    </tr>
    <tr>
      <th>pdays</th>
      <td>-1</td>
      <td>339</td>
      <td>330</td>
      <td>-1</td>
      <td>-1</td>
    </tr>
    <tr>
      <th>previous</th>
      <td>0</td>
      <td>4</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>poutcome</th>
      <td>unknown</td>
      <td>failure</td>
      <td>failure</td>
      <td>unknown</td>
      <td>unknown</td>
    </tr>
    <tr>
      <th>y</th>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
    </tr>
  </tbody>
</table>
</div>




```python
data0.isnull().sum() # Need to check if there are missing values. Some models cannot handle missing values.
```




    age          0
    job          0
    marital      0
    education    0
    default      0
    balance      0
    housing      0
    loan         0
    contact      0
    day          0
    month        0
    duration     0
    campaign     0
    pdays        0
    previous     0
    poutcome     0
    y            0
    dtype: int64




```python
data0.info()
```

    <class 'pandas.core.frame.DataFrame'>
    Int64Index: 4521 entries, 0 to 4520
    Data columns (total 17 columns):
     #   Column     Non-Null Count  Dtype 
    ---  ------     --------------  ----- 
     0   age        4521 non-null   int64 
     1   job        4521 non-null   object
     2   marital    4521 non-null   object
     3   education  4521 non-null   object
     4   default    4521 non-null   object
     5   balance    4521 non-null   int64 
     6   housing    4521 non-null   object
     7   loan       4521 non-null   object
     8   contact    4521 non-null   object
     9   day        4521 non-null   int64 
     10  month      4521 non-null   object
     11  duration   4521 non-null   int64 
     12  campaign   4521 non-null   int64 
     13  pdays      4521 non-null   int64 
     14  previous   4521 non-null   int64 
     15  poutcome   4521 non-null   object
     16  y          4521 non-null   object
    dtypes: int64(7), object(10)
    memory usage: 635.8+ KB


### Procedure (Step 1): Pre-processsing

Convert Categorical values to 0, 1


```python
data0 = pd.concat([data0, pd.get_dummies(data0["job"], prefix = "job"), 
                      pd.get_dummies(data0["marital"], prefix = "marital"), 
                      pd.get_dummies(data0["education"], prefix = "education"),
                      pd.get_dummies(data0["housing"], prefix = "housing"),
                      pd.get_dummies(data0["loan"], prefix = "loan"),
                      pd.get_dummies(data0["contact"], prefix = "contact"),
                      pd.get_dummies(data0["default"], prefix = "default"),
                      pd.get_dummies(data0["poutcome"], prefix = "poutcome")], axis = 1)
                        
# Dropped additional variables from those above to avoid copious columns
data0 = data0.drop(["job", "marital", "education", "housing", "loan", "contact", "month", "default", "poutcome", "pdays", "day"], axis = 1)

data0["y"] = data0["y"].apply(lambda x: 1 if x == "yes" else 0) #apply() apply a if function to transform Attrition from Yes/No to 1/0. 

data0.head().transpose()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>0</th>
      <th>1</th>
      <th>2</th>
      <th>3</th>
      <th>4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>age</th>
      <td>30</td>
      <td>33</td>
      <td>35</td>
      <td>30</td>
      <td>59</td>
    </tr>
    <tr>
      <th>balance</th>
      <td>1787</td>
      <td>4789</td>
      <td>1350</td>
      <td>1476</td>
      <td>0</td>
    </tr>
    <tr>
      <th>duration</th>
      <td>79</td>
      <td>220</td>
      <td>185</td>
      <td>199</td>
      <td>226</td>
    </tr>
    <tr>
      <th>campaign</th>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>4</td>
      <td>1</td>
    </tr>
    <tr>
      <th>previous</th>
      <td>0</td>
      <td>4</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>y</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_admin.</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_blue-collar</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>job_entrepreneur</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_housemaid</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_management</th>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_retired</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_self-employed</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_services</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_student</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_technician</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_unemployed</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>job_unknown</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>marital_divorced</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>marital_married</th>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>marital_single</th>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>education_primary</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>education_secondary</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>education_tertiary</th>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>education_unknown</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>housing_no</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>housing_yes</th>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>loan_no</th>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>loan_yes</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>contact_cellular</th>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>contact_telephone</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>contact_unknown</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>default_no</th>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>default_yes</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>poutcome_failure</th>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>poutcome_other</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>poutcome_success</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>poutcome_unknown</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>



### Procedure (Step 2): Create Training and Testing data, and check class distribution 


```python
from sklearn.model_selection import train_test_split


# Model structure and assumptions
X = data0.drop(['y'], axis = 1) 
y = data0['y']          

# Going with an 80/20 distribution for cross validation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

print(X_train.shape, X_test.shape)
```

    (3616, 37) (905, 37)



```python
type(X_train)
```




    pandas.core.frame.DataFrame




```python
type(y_train)
```




    pandas.core.series.Series




```python
y_train.value_counts()/len(y_train) # value_counts() returns the counts of different values in a Series, len() is total number. 
```




    0    0.88302
    1    0.11698
    Name: y, dtype: float64




```python
y_test.value_counts()/len(y_test)
```




    0    0.891713
    1    0.108287
    Name: y, dtype: float64



### Procedure (Step 3): Stratified Sampling
Stratified sampling is a sampling technique used in statistics to ensure that the sample accurately represents the population being studied. The population is divided into subgroups, or strata, based on a particular characteristic, such as age, gender, or income level. The samples are then selected from each stratum in proportion to their representation in the population. This helps to ensure that each stratum is well represented in the sample, and reduces the sampling error, leading to more accurate results. Stratified sampling is particularly useful when there are significant differences between the subgroups in the population being studied, as it helps to ensure that these differences are accurately reflected in the sample.


```python
data0YES=data0[data0['y']==1] 
data0NO=data0[data0['y']==0] 

print(data0YES.shape, data0NO.shape)

data0YES.head()
```

    (521, 38) (4000, 38)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>balance</th>
      <th>duration</th>
      <th>campaign</th>
      <th>previous</th>
      <th>y</th>
      <th>job_admin.</th>
      <th>job_blue-collar</th>
      <th>job_entrepreneur</th>
      <th>job_housemaid</th>
      <th>...</th>
      <th>loan_yes</th>
      <th>contact_cellular</th>
      <th>contact_telephone</th>
      <th>contact_unknown</th>
      <th>default_no</th>
      <th>default_yes</th>
      <th>poutcome_failure</th>
      <th>poutcome_other</th>
      <th>poutcome_success</th>
      <th>poutcome_unknown</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>13</th>
      <td>20</td>
      <td>502</td>
      <td>261</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>30</th>
      <td>68</td>
      <td>4189</td>
      <td>897</td>
      <td>2</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>33</th>
      <td>32</td>
      <td>2536</td>
      <td>958</td>
      <td>6</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>34</th>
      <td>49</td>
      <td>1235</td>
      <td>354</td>
      <td>3</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>36</th>
      <td>78</td>
      <td>229</td>
      <td>97</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 38 columns</p>
</div>




```python
YEStrain=data0YES.sample(frac=0.8,random_state=42) 
YEStest=data0YES.drop(YEStrain.index)

NOtrain=data0NO.sample(frac=0.8,random_state=42) 
NOtest=data0NO.drop(NOtrain.index)

print(YEStrain.shape, YEStest.shape, NOtrain.shape, NOtest.shape)
```

    (417, 38) (104, 38) (3200, 38) (800, 38)



```python
train=pd.concat([YEStrain,NOtrain]) #Here, we combine rows, so axis=0 which is the default value thus didn't specify
test=pd.concat([YEStest,NOtest])

X_train = train.drop(['y'], axis = 1) 
y_train = train['y'] 

X_test = test.drop(['y'], axis = 1) 
y_test = test['y'] 

print(train.shape, test.shape, X_train.shape, y_train.shape, X_test.shape, y_test.shape)
```

    (3617, 38) (904, 38) (3617, 37) (3617,) (904, 37) (904,)



```python
y_train.value_counts()/len(y_train) 
```




    0    0.884711
    1    0.115289
    Name: y, dtype: float64




```python
y_test.value_counts()/len(y_test)
```




    0    0.884956
    1    0.115044
    Name: y, dtype: float64



#### Note: As we see above the train and testing sets we created are very similar, indicating a good model structure

### Procedure (Step 4): Classification Models

### - Classification Tree
A classification tree, also known as a decision tree, is a graphical representation of a decision-making process that uses a tree-like model to classify input data into various categories or classes. The tree consists of nodes that represent input variables, decision rules, and the output classes, and branches that connect them. The tree is constructed by recursively splitting the data into smaller and smaller subsets based on the input variables until the final output class is determined. Each split is chosen based on a specific criterion, such as entropy or Gini impurity, that helps to maximize the separation between the classes. The resulting tree provides a visual representation of the decision-making process and can be used to predict the output class for new input data. Classification trees are commonly used in machine learning for classification tasks, such as identifying whether a customer will purchase a product or not, based on their demographic and behavioral characteristics.


```python
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt # This package is used to plot the tree. Here, it's used to decide the figure size.  

#model = DecisionTreeClassifier(class_weight='balanced')
model = DecisionTreeClassifier() # Fitting a decision tree model with default parameters
dt = GridSearchCV(model, param_grid={"max_depth": [0,1,2,3,4,5,6,7,8,9]}) # a dictionary with the parameter name as the key, and the list contains the options, default is 5 fold, but you can change it with additin parameters. 

dt = dt.fit(X_train, y_train) # you can also delete 'dt = '. dt.fit() modifies dt and also returns dt. 

plt.subplots(figsize=(22, 12)) # width & height, define the overall dimension of the figure
#plot_tree(dt.best_estimator_, feature_names=X_train.columns, class_names=['No','Yes'],filled=True, proportion=True) # CV built 5 trees (estimators), best_estimator_ is the one with best accuracy.
plot_tree(dt.best_estimator_, feature_names=X_train.columns, class_names=['No','Yes'],filled=True, proportion=True) 
plt.show()
```


    
![png](section4_classification_files/section4_classification_22_0.png)
    



```python
y_pred_dt = dt.predict(X_test)

print("Decision tree accuracy for test set:", dt.score(X_test, y_test)) #score() is a method for DecisionTreeClassifier, it returns the mean accuracy on the given test data and labels.

print("\nClassification report:")
print(classification_report(y_test, y_pred_dt))

print(dt.best_estimator_.feature_importances_)

print(X_train.columns) # print the column names for reference. 
```

    Decision tree accuracy for test set: 0.9027624309392265
    
    Classification report:
                  precision    recall  f1-score   support
    
               0       0.92      0.97      0.95       807
               1       0.59      0.35      0.44        98
    
        accuracy                           0.90       905
       macro avg       0.76      0.66      0.69       905
    weighted avg       0.89      0.90      0.89       905
    
    [0.         0.         0.6652602  0.         0.         0.
     0.         0.         0.         0.         0.         0.
     0.         0.         0.         0.         0.         0.
     0.         0.         0.         0.         0.         0.
     0.         0.         0.         0.         0.03208323 0.
     0.         0.         0.         0.         0.         0.30265657
     0.        ]
    Index(['age', 'balance', 'duration', 'campaign', 'previous', 'job_admin.',
           'job_blue-collar', 'job_entrepreneur', 'job_housemaid',
           'job_management', 'job_retired', 'job_self-employed', 'job_services',
           'job_student', 'job_technician', 'job_unemployed', 'job_unknown',
           'marital_divorced', 'marital_married', 'marital_single',
           'education_primary', 'education_secondary', 'education_tertiary',
           'education_unknown', 'housing_no', 'housing_yes', 'loan_no', 'loan_yes',
           'contact_cellular', 'contact_telephone', 'contact_unknown',
           'default_no', 'default_yes', 'poutcome_failure', 'poutcome_other',
           'poutcome_success', 'poutcome_unknown'],
          dtype='object')


### - Logistic Regression
Logistic regression is a statistical method used to analyze the relationship between a dependent variable and one or more independent variables. It is commonly used in binary classification problems, where the dependent variable has two possible outcomes, such as "yes" or "no", "success" or "failure", etc. The goal of logistic regression is to model the probability of the dependent variable taking on one of the two possible outcomes, given the values of the independent variables.


```python
from sklearn.linear_model import LogisticRegression

#model = LogisticRegression(class_weight='balanced')
model = LogisticRegression()
logreg = GridSearchCV(model,param_grid={"penalty": ['l1','l2']})

logreg.fit(X_train, y_train)

y_pred_log = logreg.predict(X_test)

print("Logistic regression accuracy for test set:", logreg.score(X_test, y_test))
print("\nClassification report:")
print(classification_report(y_test, y_pred_log))
print(logreg.best_estimator_.coef_)
print(logreg.best_estimator_.intercept_)
print(X_train.columns)
```

    Logistic regression accuracy for test set: 0.8906077348066298
    
    Classification report:
                  precision    recall  f1-score   support
    
               0       0.91      0.97      0.94       807
               1       0.49      0.20      0.29        98
    
        accuracy                           0.89       905
       macro avg       0.70      0.59      0.61       905
    weighted avg       0.86      0.89      0.87       905
    
    [[-1.25021509e-02 -8.81252312e-06  4.34100611e-03 -1.54106427e-01
       5.85642036e-02  8.11941688e-03 -3.88451051e-01 -1.01783132e-01
       2.73570471e-03  1.52126699e-02  2.85263030e-01 -3.72568087e-02
      -1.29764890e-01  2.40430798e-03 -1.42606223e-01 -5.30325099e-02
       3.00721579e-02  8.26228079e-02 -3.06407852e-01 -2.85302284e-01
      -8.59724863e-02 -3.69030624e-01 -4.40202320e-03 -4.96821942e-02
       2.37658478e-01 -7.46745806e-01 -1.41644251e-01 -3.67443076e-01
       7.71246775e-02  7.93613594e-02 -6.65573364e-01 -5.11525645e-01
       2.43831802e-03 -2.37764365e-01  2.00768245e-02  4.81190309e-01
      -7.72590096e-01]]
    [-0.51144876]
    Index(['age', 'balance', 'duration', 'campaign', 'previous', 'job_admin.',
           'job_blue-collar', 'job_entrepreneur', 'job_housemaid',
           'job_management', 'job_retired', 'job_self-employed', 'job_services',
           'job_student', 'job_technician', 'job_unemployed', 'job_unknown',
           'marital_divorced', 'marital_married', 'marital_single',
           'education_primary', 'education_secondary', 'education_tertiary',
           'education_unknown', 'housing_no', 'housing_yes', 'loan_no', 'loan_yes',
           'contact_cellular', 'contact_telephone', 'contact_unknown',
           'default_no', 'default_yes', 'poutcome_failure', 'poutcome_other',
           'poutcome_success', 'poutcome_unknown'],
          dtype='object')


### - Random Forest
Random forests are highly flexible and can handle a wide range of data types, including numerical, categorical, and missing data. They are also capable of handling high-dimensional data and can detect non-linear relationships between variables. Due to their accuracy, robustness, and versatility, random forests have become one of the most popular machine learning algorithms in statistics and data science.


```python
from sklearn.ensemble import RandomForestClassifier

#model = RandomForestClassifier(class_weight='balanced_subsample')
model = RandomForestClassifier()
rf = GridSearchCV(model,param_grid={"max_depth": [0,1,2,3,4,5,6,7,8,9]})
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Random forest accuracy for test set:", rf.score(X_test, y_test))
print("\nClassification report:")
print(classification_report(y_test, y_pred_rf))
```


```python
data_pred=X_test
data_pred['true_y']=y_test
data_pred['pred_y']=y_pred_rf 
data_pred.to_excel('Final_Data_Predictions.xlsx', index=None)
data_pred.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>balance</th>
      <th>duration</th>
      <th>campaign</th>
      <th>previous</th>
      <th>job_admin.</th>
      <th>job_blue-collar</th>
      <th>job_entrepreneur</th>
      <th>job_housemaid</th>
      <th>job_management</th>
      <th>...</th>
      <th>contact_telephone</th>
      <th>contact_unknown</th>
      <th>default_no</th>
      <th>default_yes</th>
      <th>poutcome_failure</th>
      <th>poutcome_other</th>
      <th>poutcome_success</th>
      <th>poutcome_unknown</th>
      <th>true_y</th>
      <th>pred_y</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2398</th>
      <td>51</td>
      <td>-2082</td>
      <td>123</td>
      <td>6</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>800</th>
      <td>50</td>
      <td>2881</td>
      <td>510</td>
      <td>2</td>
      <td>5</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2288</th>
      <td>50</td>
      <td>1412</td>
      <td>131</td>
      <td>3</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2344</th>
      <td>37</td>
      <td>0</td>
      <td>247</td>
      <td>13</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>...</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3615</th>
      <td>31</td>
      <td>757</td>
      <td>343</td>
      <td>2</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 39 columns</p>
</div>



## Results & Discussion

The initial model had too many variables, but after reducing them, the classification models performed better. The testing and training ratios were similar for all models. Overall accuracy, precision, and recall were significantly higher than random guessing. Each model highlighted different important features for predicting the outcome, with the decision tree emphasizing call duration and previous outcome success, and the logistic regression providing insight into the strength of individual predictors. However, the random forest provided the least insight into the dataset's predictive power. Overall, the initial model structure provided a strong predictive framework.
