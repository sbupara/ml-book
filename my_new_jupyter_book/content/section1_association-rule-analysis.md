# §1: Association Rule Analysis


### Purpose and Motivation
In our first section, we will showcase the use of association rule analysis in a marketing management context. We will employ a publicly available dataset of car insurance cold calls to uncover successful outcome associations based on customer marketing interactions. As a marketing manager, you may encounter situations where you have an unstructured dataset and aim to optimize your workforce strategy and increase sales based on previous successful executions. By using association rule analysis, you can gain valuable insights, such as the fact that customers tend to purchase two items simultaneously, suggesting that it may be advantageous to place those items in the same area to boost overall sales. Our use of an ideal dataset for association rule analysis will allow us to optimize marketing strategies based on data-driven insights. To begin, we will import two commonly used external libraries, numpy and pandas, which we will alias as np and pd, respectively, to simplify the rest of the code. Before performing the statistical procedures, we will first need to import and preprocess the data.

  ### Data
  
  Source:	https://www.kaggle.com/kondla/carinsurance


```python
#Import libraries
import numpy as np
import pandas as pd 

#Read contents of the csv file into a variable
data = pd.read_csv("carinsurance_train.csv")

#Confirm data is as expected
data.head()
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
      <th>Id</th>
      <th>Age</th>
      <th>Job</th>
      <th>Marital</th>
      <th>Education</th>
      <th>Default</th>
      <th>Balance</th>
      <th>HHInsurance</th>
      <th>CarLoan</th>
      <th>Communication</th>
      <th>LastContactDay</th>
      <th>LastContactMonth</th>
      <th>NoOfContacts</th>
      <th>DaysPassed</th>
      <th>PrevAttempts</th>
      <th>Outcome</th>
      <th>CallStart</th>
      <th>CallEnd</th>
      <th>CarInsurance</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>32</td>
      <td>management</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>1218</td>
      <td>1</td>
      <td>0</td>
      <td>telephone</td>
      <td>28</td>
      <td>jan</td>
      <td>2</td>
      <td>-1</td>
      <td>0</td>
      <td>NaN</td>
      <td>13:45:20</td>
      <td>13:46:30</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>32</td>
      <td>blue-collar</td>
      <td>married</td>
      <td>primary</td>
      <td>0</td>
      <td>1156</td>
      <td>1</td>
      <td>0</td>
      <td>NaN</td>
      <td>26</td>
      <td>may</td>
      <td>5</td>
      <td>-1</td>
      <td>0</td>
      <td>NaN</td>
      <td>14:49:03</td>
      <td>14:52:08</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>29</td>
      <td>management</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>637</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>3</td>
      <td>jun</td>
      <td>1</td>
      <td>119</td>
      <td>1</td>
      <td>failure</td>
      <td>16:30:24</td>
      <td>16:36:04</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>25</td>
      <td>student</td>
      <td>single</td>
      <td>primary</td>
      <td>0</td>
      <td>373</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>11</td>
      <td>may</td>
      <td>2</td>
      <td>-1</td>
      <td>0</td>
      <td>NaN</td>
      <td>12:06:43</td>
      <td>12:20:22</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>30</td>
      <td>management</td>
      <td>married</td>
      <td>tertiary</td>
      <td>0</td>
      <td>2694</td>
      <td>0</td>
      <td>0</td>
      <td>cellular</td>
      <td>3</td>
      <td>jun</td>
      <td>1</td>
      <td>-1</td>
      <td>0</td>
      <td>NaN</td>
      <td>14:35:44</td>
      <td>14:38:56</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
data.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 4000 entries, 0 to 3999
    Data columns (total 19 columns):
     #   Column            Non-Null Count  Dtype 
    ---  ------            --------------  ----- 
     0   Id                4000 non-null   int64 
     1   Age               4000 non-null   int64 
     2   Job               3981 non-null   object
     3   Marital           4000 non-null   object
     4   Education         3831 non-null   object
     5   Default           4000 non-null   int64 
     6   Balance           4000 non-null   int64 
     7   HHInsurance       4000 non-null   int64 
     8   CarLoan           4000 non-null   int64 
     9   Communication     3098 non-null   object
     10  LastContactDay    4000 non-null   int64 
     11  LastContactMonth  4000 non-null   object
     12  NoOfContacts      4000 non-null   int64 
     13  DaysPassed        4000 non-null   int64 
     14  PrevAttempts      4000 non-null   int64 
     15  Outcome           958 non-null    object
     16  CallStart         4000 non-null   object
     17  CallEnd           4000 non-null   object
     18  CarInsurance      4000 non-null   int64 
    dtypes: int64(11), object(8)
    memory usage: 593.9+ KB


### Procedure (Step 1): Pre-Processing


```python
# Drop attributes that are numeric and will be difficult to discretize

data = data.drop(["Id", "LastContactDay", "LastContactMonth", "CallStart", "CallEnd", "NoOfContacts", "DaysPassed", "PrevAttempts"], axis = 1)
```


```python
# Discretize the numeric values I want to keep

data['Age']=pd.qcut(data['Age'],3 ) 

data['Balance']=pd.qcut(data['Balance'],3 )

data.head()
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
      <th>Age</th>
      <th>Job</th>
      <th>Marital</th>
      <th>Education</th>
      <th>Default</th>
      <th>Balance</th>
      <th>HHInsurance</th>
      <th>CarLoan</th>
      <th>Communication</th>
      <th>Outcome</th>
      <th>CarInsurance</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>(17.999, 34.0]</td>
      <td>management</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(1075.0, 98417.0]</td>
      <td>1</td>
      <td>0</td>
      <td>telephone</td>
      <td>NaN</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(17.999, 34.0]</td>
      <td>blue-collar</td>
      <td>married</td>
      <td>primary</td>
      <td>0</td>
      <td>(1075.0, 98417.0]</td>
      <td>1</td>
      <td>0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>(17.999, 34.0]</td>
      <td>management</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(228.0, 1075.0]</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>failure</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>(17.999, 34.0]</td>
      <td>student</td>
      <td>single</td>
      <td>primary</td>
      <td>0</td>
      <td>(228.0, 1075.0]</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>NaN</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>(17.999, 34.0]</td>
      <td>management</td>
      <td>married</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(1075.0, 98417.0]</td>
      <td>0</td>
      <td>0</td>
      <td>cellular</td>
      <td>NaN</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
data.isnull().sum()
```




    Age                 0
    Job                19
    Marital             0
    Education         169
    Default             0
    Balance             0
    HHInsurance         0
    CarLoan             0
    Communication     902
    Outcome          3042
    CarInsurance        0
    dtype: int64




```python
data.replace(np.nan, 'unknown')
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
      <th>Age</th>
      <th>Job</th>
      <th>Marital</th>
      <th>Education</th>
      <th>Default</th>
      <th>Balance</th>
      <th>HHInsurance</th>
      <th>CarLoan</th>
      <th>Communication</th>
      <th>Outcome</th>
      <th>CarInsurance</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>(17.999, 34.0]</td>
      <td>management</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(1075.0, 98417.0]</td>
      <td>1</td>
      <td>0</td>
      <td>telephone</td>
      <td>unknown</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(17.999, 34.0]</td>
      <td>blue-collar</td>
      <td>married</td>
      <td>primary</td>
      <td>0</td>
      <td>(1075.0, 98417.0]</td>
      <td>1</td>
      <td>0</td>
      <td>unknown</td>
      <td>unknown</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>(17.999, 34.0]</td>
      <td>management</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(228.0, 1075.0]</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>failure</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>(17.999, 34.0]</td>
      <td>student</td>
      <td>single</td>
      <td>primary</td>
      <td>0</td>
      <td>(228.0, 1075.0]</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>unknown</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>(17.999, 34.0]</td>
      <td>management</td>
      <td>married</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(1075.0, 98417.0]</td>
      <td>0</td>
      <td>0</td>
      <td>cellular</td>
      <td>unknown</td>
      <td>0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>3995</th>
      <td>(17.999, 34.0]</td>
      <td>technician</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(-3058.001, 228.0]</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>failure</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3996</th>
      <td>(45.0, 95.0]</td>
      <td>admin.</td>
      <td>divorced</td>
      <td>secondary</td>
      <td>0</td>
      <td>(-3058.001, 228.0]</td>
      <td>1</td>
      <td>1</td>
      <td>cellular</td>
      <td>unknown</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3997</th>
      <td>(17.999, 34.0]</td>
      <td>admin.</td>
      <td>single</td>
      <td>secondary</td>
      <td>0</td>
      <td>(-3058.001, 228.0]</td>
      <td>0</td>
      <td>1</td>
      <td>cellular</td>
      <td>unknown</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3998</th>
      <td>(34.0, 45.0]</td>
      <td>entrepreneur</td>
      <td>single</td>
      <td>tertiary</td>
      <td>0</td>
      <td>(228.0, 1075.0]</td>
      <td>1</td>
      <td>0</td>
      <td>cellular</td>
      <td>failure</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3999</th>
      <td>(34.0, 45.0]</td>
      <td>services</td>
      <td>married</td>
      <td>primary</td>
      <td>0</td>
      <td>(-3058.001, 228.0]</td>
      <td>1</td>
      <td>0</td>
      <td>unknown</td>
      <td>unknown</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>4000 rows × 11 columns</p>
</div>




```python
data['Age'].unique()
```




    [(17.999, 34.0], (34.0, 45.0], (45.0, 95.0]]
    Categories (3, interval[float64]): [(17.999, 34.0] < (34.0, 45.0] < (45.0, 95.0]]




```python
data['Balance'].unique()
```




    [(1075.0, 98417.0], (228.0, 1075.0], (-3058.001, 228.0]]
    Categories (3, interval[float64]): [(-3058.001, 228.0] < (228.0, 1075.0] < (1075.0, 98417.0]]




```python
data.to_csv('Buyers_Discrete.csv', sep='\t',index=None)
```


```python
file1=open('Buyers_Discrete.csv','r')

transactions01 = [] 

line=file1.readline() #header
h=line.strip().split("\t")
#print(h)
no_columns=len(h)

line=file1.readline() #first line of data

while line:
    values=line.strip().split("\t")         #split by tab \t
    has_item = {}
    for i in range(no_columns):                     #for each of columns
        item=h[i]+'='+values[i]           
        has_item[item] = 1
    transactions01.append(has_item)   
    line=file1.readline()

file1.close()

data = pd.DataFrame(transactions01)

data.fillna(0, inplace = True)

data.to_csv('Buyers-Items.csv', sep='\t',index=None)

data.head()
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
      <th>Age=(17.999, 34.0]</th>
      <th>Job=management</th>
      <th>Marital=single</th>
      <th>Education=tertiary</th>
      <th>Default=0</th>
      <th>Balance=(1075.0, 98417.0]</th>
      <th>HHInsurance=1</th>
      <th>CarLoan=0</th>
      <th>Communication=telephone</th>
      <th>Outcome=</th>
      <th>...</th>
      <th>Default=1</th>
      <th>Job=self-employed</th>
      <th>Education=</th>
      <th>Outcome=other</th>
      <th>Job=retired</th>
      <th>Outcome=success</th>
      <th>Job=</th>
      <th>Job=housemaid</th>
      <th>Job=entrepreneur</th>
      <th>Job=unemployed</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 40 columns</p>
</div>



### Procedure (Step 2): Generate Frequency Itemsets
Generating frequency itemsets is a key step in association rule analysis. The statistical procedure involves identifying sets of items that occur together in a dataset with a frequency that exceeds a given threshold, known as the support threshold. Once frequent itemsets have been identified, association rule analysis can be used to explore the relationships between the items in the dataset.

- By FP-Growth


```python
from mlxtend.frequent_patterns import fpgrowth
freq_itemsets = fpgrowth(data, min_support = 0.05, use_colnames = True)
freq_itemsets.to_csv('Final_Buyers-Items.csv', sep='\t',index=None)
freq_itemsets.tail()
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
      <th>support</th>
      <th>itemsets</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4359</th>
      <td>0.05400</td>
      <td>(Default=0, Job=retired, HHInsurance=0)</td>
    </tr>
    <tr>
      <th>4360</th>
      <td>0.05375</td>
      <td>(Job=retired, HHInsurance=0, Age=(45.0, 95.0])</td>
    </tr>
    <tr>
      <th>4361</th>
      <td>0.05025</td>
      <td>(Job=retired, HHInsurance=0, CarLoan=0)</td>
    </tr>
    <tr>
      <th>4362</th>
      <td>0.05325</td>
      <td>(Default=0, Job=retired, HHInsurance=0, Age=(4...</td>
    </tr>
    <tr>
      <th>4363</th>
      <td>0.05025</td>
      <td>(Default=0, Job=retired, HHInsurance=0, CarLoa...</td>
    </tr>
  </tbody>
</table>
</div>



### Procedure (Step 4): Generate Association Rules
Association rules are generated by examining the co-occurrence of items within frequent itemsets and calculating measures of association, such as confidence and lift.


```python
from mlxtend.frequent_patterns import association_rules
rules = association_rules(freq_itemsets, metric = "lift", min_threshold = 2)
rules.to_csv('Final_Buyers-Rules.csv', sep='\t',index=None)
rules.head()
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
      <th>antecedents</th>
      <th>consequents</th>
      <th>antecedent support</th>
      <th>consequent support</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
      <th>leverage</th>
      <th>conviction</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>(Communication=cellular, Age=(17.999, 34.0])</td>
      <td>(Marital=single)</td>
      <td>0.25925</td>
      <td>0.30325</td>
      <td>0.15725</td>
      <td>0.606557</td>
      <td>2.000189</td>
      <td>0.078632</td>
      <td>1.770906</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(Communication=cellular, Marital=single)</td>
      <td>(Age=(17.999, 34.0])</td>
      <td>0.22650</td>
      <td>0.34100</td>
      <td>0.15725</td>
      <td>0.694260</td>
      <td>2.035955</td>
      <td>0.080013</td>
      <td>2.155430</td>
    </tr>
    <tr>
      <th>2</th>
      <td>(Age=(17.999, 34.0])</td>
      <td>(Communication=cellular, Marital=single)</td>
      <td>0.34100</td>
      <td>0.22650</td>
      <td>0.15725</td>
      <td>0.461144</td>
      <td>2.035955</td>
      <td>0.080013</td>
      <td>1.435448</td>
    </tr>
    <tr>
      <th>3</th>
      <td>(Marital=single)</td>
      <td>(Communication=cellular, Age=(17.999, 34.0])</td>
      <td>0.30325</td>
      <td>0.25925</td>
      <td>0.15725</td>
      <td>0.518549</td>
      <td>2.000189</td>
      <td>0.078632</td>
      <td>1.538578</td>
    </tr>
    <tr>
      <th>4</th>
      <td>(Communication=cellular, Outcome=, Marital=sin...</td>
      <td>(Age=(17.999, 34.0])</td>
      <td>0.15000</td>
      <td>0.34100</td>
      <td>0.10500</td>
      <td>0.700000</td>
      <td>2.052786</td>
      <td>0.053850</td>
      <td>2.196667</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Filter association rules based on successful outcomes 

rules_filtered=rules[rules['consequents']=={'Outcome=success'}]     #Can specify condition to filter rules
rules_filtered.head()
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
      <th>antecedents</th>
      <th>consequents</th>
      <th>antecedent support</th>
      <th>consequent support</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
      <th>leverage</th>
      <th>conviction</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3759</th>
      <td>(CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.40100</td>
      <td>0.0815</td>
      <td>0.07275</td>
      <td>0.181421</td>
      <td>2.226030</td>
      <td>0.040068</td>
      <td>1.122067</td>
    </tr>
    <tr>
      <th>3761</th>
      <td>(Default=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.39750</td>
      <td>0.0815</td>
      <td>0.07275</td>
      <td>0.183019</td>
      <td>2.245630</td>
      <td>0.040354</td>
      <td>1.124261</td>
    </tr>
    <tr>
      <th>3765</th>
      <td>(CarLoan=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.36300</td>
      <td>0.0815</td>
      <td>0.07025</td>
      <td>0.193526</td>
      <td>2.374554</td>
      <td>0.040666</td>
      <td>1.138909</td>
    </tr>
    <tr>
      <th>3769</th>
      <td>(Communication=cellular, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.32825</td>
      <td>0.0815</td>
      <td>0.06600</td>
      <td>0.201066</td>
      <td>2.467071</td>
      <td>0.039248</td>
      <td>1.149657</td>
    </tr>
    <tr>
      <th>3773</th>
      <td>(Default=0, CarLoan=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.36100</td>
      <td>0.0815</td>
      <td>0.07025</td>
      <td>0.194598</td>
      <td>2.387710</td>
      <td>0.040829</td>
      <td>1.140425</td>
    </tr>
  </tbody>
</table>
</div>




```python
rules_filtered.sort_values('lift', ascending = False)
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
      <th>antecedents</th>
      <th>consequents</th>
      <th>antecedent support</th>
      <th>consequent support</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
      <th>leverage</th>
      <th>conviction</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3856</th>
      <td>(Default=0, Communication=cellular, HHInsuranc...</td>
      <td>(Outcome=success)</td>
      <td>0.21375</td>
      <td>0.0815</td>
      <td>0.05000</td>
      <td>0.233918</td>
      <td>2.870161</td>
      <td>0.032579</td>
      <td>1.198958</td>
    </tr>
    <tr>
      <th>3849</th>
      <td>(Communication=cellular, HHInsurance=0, CarIns...</td>
      <td>(Outcome=success)</td>
      <td>0.21500</td>
      <td>0.0815</td>
      <td>0.05000</td>
      <td>0.232558</td>
      <td>2.853474</td>
      <td>0.032478</td>
      <td>1.196833</td>
    </tr>
    <tr>
      <th>3832</th>
      <td>(Default=0, HHInsurance=0, CarLoan=0, CarInsur...</td>
      <td>(Outcome=success)</td>
      <td>0.23725</td>
      <td>0.0815</td>
      <td>0.05475</td>
      <td>0.230769</td>
      <td>2.831524</td>
      <td>0.035414</td>
      <td>1.194050</td>
    </tr>
    <tr>
      <th>3825</th>
      <td>(HHInsurance=0, CarLoan=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.23850</td>
      <td>0.0815</td>
      <td>0.05475</td>
      <td>0.229560</td>
      <td>2.816684</td>
      <td>0.035312</td>
      <td>1.192176</td>
    </tr>
    <tr>
      <th>3817</th>
      <td>(Default=0, HHInsurance=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.25150</td>
      <td>0.0815</td>
      <td>0.05600</td>
      <td>0.222664</td>
      <td>2.732074</td>
      <td>0.035503</td>
      <td>1.181600</td>
    </tr>
    <tr>
      <th>3813</th>
      <td>(HHInsurance=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.25325</td>
      <td>0.0815</td>
      <td>0.05600</td>
      <td>0.221125</td>
      <td>2.713195</td>
      <td>0.035360</td>
      <td>1.179266</td>
    </tr>
    <tr>
      <th>3796</th>
      <td>(Default=0, Communication=cellular, CarLoan=0,...</td>
      <td>(Outcome=success)</td>
      <td>0.29700</td>
      <td>0.0815</td>
      <td>0.06400</td>
      <td>0.215488</td>
      <td>2.644027</td>
      <td>0.039794</td>
      <td>1.170792</td>
    </tr>
    <tr>
      <th>3789</th>
      <td>(Communication=cellular, CarLoan=0, CarInsuran...</td>
      <td>(Outcome=success)</td>
      <td>0.29850</td>
      <td>0.0815</td>
      <td>0.06400</td>
      <td>0.214405</td>
      <td>2.630741</td>
      <td>0.039672</td>
      <td>1.169178</td>
    </tr>
    <tr>
      <th>3781</th>
      <td>(Default=0, Communication=cellular, CarInsuran...</td>
      <td>(Outcome=success)</td>
      <td>0.32525</td>
      <td>0.0815</td>
      <td>0.06600</td>
      <td>0.202921</td>
      <td>2.489826</td>
      <td>0.039492</td>
      <td>1.152332</td>
    </tr>
    <tr>
      <th>3769</th>
      <td>(Communication=cellular, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.32825</td>
      <td>0.0815</td>
      <td>0.06600</td>
      <td>0.201066</td>
      <td>2.467071</td>
      <td>0.039248</td>
      <td>1.149657</td>
    </tr>
    <tr>
      <th>3773</th>
      <td>(Default=0, CarLoan=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.36100</td>
      <td>0.0815</td>
      <td>0.07025</td>
      <td>0.194598</td>
      <td>2.387710</td>
      <td>0.040829</td>
      <td>1.140425</td>
    </tr>
    <tr>
      <th>3765</th>
      <td>(CarLoan=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.36300</td>
      <td>0.0815</td>
      <td>0.07025</td>
      <td>0.193526</td>
      <td>2.374554</td>
      <td>0.040666</td>
      <td>1.138909</td>
    </tr>
    <tr>
      <th>3761</th>
      <td>(Default=0, CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.39750</td>
      <td>0.0815</td>
      <td>0.07275</td>
      <td>0.183019</td>
      <td>2.245630</td>
      <td>0.040354</td>
      <td>1.124261</td>
    </tr>
    <tr>
      <th>3759</th>
      <td>(CarInsurance=1)</td>
      <td>(Outcome=success)</td>
      <td>0.40100</td>
      <td>0.0815</td>
      <td>0.07275</td>
      <td>0.181421</td>
      <td>2.226030</td>
      <td>0.040068</td>
      <td>1.122067</td>
    </tr>
  </tbody>
</table>
</div>



## Results & Discussion

Association rule analysis has played a crucial role in discovering the rules that increase a bank customer's likelihood of purchasing insurance, resulting in a potential marketing performance improvement ranging from approximately 120%-180% increase in success rate. Most of the rules identified by association rule analysis suggest that customers who buy insurance are existing insurance subscribers, highlighting the importance of customer loyalty. Moreover, the overall trend observed through association rule analysis is that potential customers tend to possess attributes reflecting "responsible" decision-making, such as having car and home owners insurance, and not having a car loan or credit in default. Importantly, association rule analysis has shown that cellular marketing tends to be the most successful method of reaching out to such potential customers.
