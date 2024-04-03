# §2: Clustering


### Purpose and Motivation
For this section, We will import a public HR Dataset to perform a statistical technique reffered to as K-Means clustering focusing primarily on two attributes, Salary and Absences. The aim of clustering in this example is to segment employees into categories by their salary and absences. In certain business contexts, insights derived from this type of analysis may help guide decision-making for steering workforce development to improve general efficiency. This form of clustering is widely used in marketing for identifying customer segments, which can be instrumental for creating effectively segmented marketing campaigns, thereby increasing sales. As in the previous section, we will import and leverage libraries and our data. These attributes are numeric, but we will need to perform normalization to perform the analysis.

### Data

Source:	https://www.kaggle.com/rhuebner/human-resources-data-set


```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler  #Range transformation, between [0,1]
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd       # import the entire packge, so all the functions defined there is available

data = pd.read_excel('HRDataset_v14.xlsx').dropna()

data.head()    #show top 5 rows of the data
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
      <th>Employee_Name</th>
      <th>EmpID</th>
      <th>MarriedID</th>
      <th>MaritalStatusID</th>
      <th>GenderID</th>
      <th>EmpStatusID</th>
      <th>DeptID</th>
      <th>PerfScoreID</th>
      <th>FromDiversityJobFairID</th>
      <th>Salary</th>
      <th>...</th>
      <th>ManagerName</th>
      <th>ManagerID</th>
      <th>RecruitmentSource</th>
      <th>PerformanceScore</th>
      <th>EngagementSurvey</th>
      <th>EmpSatisfaction</th>
      <th>SpecialProjectsCount</th>
      <th>LastPerformanceReview_Date</th>
      <th>DaysLateLast30</th>
      <th>Absences</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>Ait Sidi, Karthikeyan</td>
      <td>10084</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>3</td>
      <td>3</td>
      <td>0</td>
      <td>104437</td>
      <td>...</td>
      <td>Simon Roup</td>
      <td>4.0</td>
      <td>Indeed</td>
      <td>Fully Meets</td>
      <td>4.96</td>
      <td>3</td>
      <td>6</td>
      <td>2016-02-24</td>
      <td>0</td>
      <td>17</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Akinkuolie, Sarah</td>
      <td>10196</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>0</td>
      <td>64955</td>
      <td>...</td>
      <td>Kissy Sullivan</td>
      <td>20.0</td>
      <td>LinkedIn</td>
      <td>Fully Meets</td>
      <td>3.02</td>
      <td>3</td>
      <td>0</td>
      <td>2012-05-15</td>
      <td>0</td>
      <td>3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Anderson, Carol</td>
      <td>10069</td>
      <td>0</td>
      <td>2</td>
      <td>0</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>0</td>
      <td>50825</td>
      <td>...</td>
      <td>Webster Butler</td>
      <td>39.0</td>
      <td>Google Search</td>
      <td>Fully Meets</td>
      <td>5.00</td>
      <td>4</td>
      <td>0</td>
      <td>2016-02-01</td>
      <td>0</td>
      <td>2</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Baczenski, Rachael</td>
      <td>10252</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>1</td>
      <td>54670</td>
      <td>...</td>
      <td>David Stanley</td>
      <td>14.0</td>
      <td>Diversity Job Fair</td>
      <td>Fully Meets</td>
      <td>4.20</td>
      <td>4</td>
      <td>0</td>
      <td>2016-01-30</td>
      <td>0</td>
      <td>12</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Barbara, Thomas</td>
      <td>10242</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>1</td>
      <td>47211</td>
      <td>...</td>
      <td>Kissy Sullivan</td>
      <td>20.0</td>
      <td>Diversity Job Fair</td>
      <td>Fully Meets</td>
      <td>4.20</td>
      <td>3</td>
      <td>0</td>
      <td>2016-05-06</td>
      <td>0</td>
      <td>15</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 36 columns</p>
</div>




```python
cols = list(pd.Series(data.columns).unique())
colsToDrop = list(set(data.columns)-set(cols))

data = data.drop(labels=colsToDrop, axis=1)

print(list(data.columns))
```

    ['Employee_Name', 'EmpID', 'MarriedID', 'MaritalStatusID', 'GenderID', 'EmpStatusID', 'DeptID', 'PerfScoreID', 'FromDiversityJobFairID', 'Salary', 'Termd', 'PositionID', 'Position', 'State', 'Zip', 'DOB', 'Sex', 'MaritalDesc', 'CitizenDesc', 'HispanicLatino', 'RaceDesc', 'DateofHire', 'DateofTermination', 'TermReason', 'EmploymentStatus', 'Department', 'ManagerName', 'ManagerID', 'RecruitmentSource', 'PerformanceScore', 'EngagementSurvey', 'EmpSatisfaction', 'SpecialProjectsCount', 'LastPerformanceReview_Date', 'DaysLateLast30', 'Absences']


### Procedure (Step 1): Pre-Processing


```python
subdata = data[['Salary', 'Absences']]    #select a subset columns
subdata.head()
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
      <th>Salary</th>
      <th>Absences</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>104437</td>
      <td>17</td>
    </tr>
    <tr>
      <th>2</th>
      <td>64955</td>
      <td>3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>50825</td>
      <td>2</td>
    </tr>
    <tr>
      <th>10</th>
      <td>54670</td>
      <td>12</td>
    </tr>
    <tr>
      <th>11</th>
      <td>47211</td>
      <td>15</td>
    </tr>
  </tbody>
</table>
</div>




```python
## Normalize the two columns to be used for clustering into a more comparable range 

scaler1=MinMaxScaler() #create an object

scaler1.fit(subdata)

newdata=scaler1.transform(subdata)

pd.DataFrame(newdata).head()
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.571041</td>
      <td>0.842105</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.190982</td>
      <td>0.105263</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.054965</td>
      <td>0.052632</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.091978</td>
      <td>0.578947</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.020176</td>
      <td>0.736842</td>
    </tr>
  </tbody>
</table>
</div>



### Procedure (Step 2): K-Means Clustering


```python
K = 2

ClusterResult = KMeans(n_clusters=K, random_state=0).fit(newdata)

data['labels'] = ClusterResult.labels_     #as a new column called "labels"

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
      <th>Employee_Name</th>
      <th>EmpID</th>
      <th>MarriedID</th>
      <th>MaritalStatusID</th>
      <th>GenderID</th>
      <th>EmpStatusID</th>
      <th>DeptID</th>
      <th>PerfScoreID</th>
      <th>FromDiversityJobFairID</th>
      <th>Salary</th>
      <th>...</th>
      <th>ManagerID</th>
      <th>RecruitmentSource</th>
      <th>PerformanceScore</th>
      <th>EngagementSurvey</th>
      <th>EmpSatisfaction</th>
      <th>SpecialProjectsCount</th>
      <th>LastPerformanceReview_Date</th>
      <th>DaysLateLast30</th>
      <th>Absences</th>
      <th>labels</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>Ait Sidi, Karthikeyan</td>
      <td>10084</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>3</td>
      <td>3</td>
      <td>0</td>
      <td>104437</td>
      <td>...</td>
      <td>4.0</td>
      <td>Indeed</td>
      <td>Fully Meets</td>
      <td>4.96</td>
      <td>3</td>
      <td>6</td>
      <td>2016-02-24</td>
      <td>0</td>
      <td>17</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Akinkuolie, Sarah</td>
      <td>10196</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>0</td>
      <td>64955</td>
      <td>...</td>
      <td>20.0</td>
      <td>LinkedIn</td>
      <td>Fully Meets</td>
      <td>3.02</td>
      <td>3</td>
      <td>0</td>
      <td>2012-05-15</td>
      <td>0</td>
      <td>3</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Anderson, Carol</td>
      <td>10069</td>
      <td>0</td>
      <td>2</td>
      <td>0</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>0</td>
      <td>50825</td>
      <td>...</td>
      <td>39.0</td>
      <td>Google Search</td>
      <td>Fully Meets</td>
      <td>5.00</td>
      <td>4</td>
      <td>0</td>
      <td>2016-02-01</td>
      <td>0</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Baczenski, Rachael</td>
      <td>10252</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>1</td>
      <td>54670</td>
      <td>...</td>
      <td>14.0</td>
      <td>Diversity Job Fair</td>
      <td>Fully Meets</td>
      <td>4.20</td>
      <td>4</td>
      <td>0</td>
      <td>2016-01-30</td>
      <td>0</td>
      <td>12</td>
      <td>0</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Barbara, Thomas</td>
      <td>10242</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>1</td>
      <td>47211</td>
      <td>...</td>
      <td>20.0</td>
      <td>Diversity Job Fair</td>
      <td>Fully Meets</td>
      <td>4.20</td>
      <td>3</td>
      <td>0</td>
      <td>2016-05-06</td>
      <td>0</td>
      <td>15</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 37 columns</p>
</div>




```python
data.to_excel('Bupara_Final_Clustering-Kmeans-Results.xlsx', index=None)     #write the data to an Excel file called results.xlsx
```


```python
type(data)    #show the type of data
```




    pandas.core.frame.DataFrame




```python
type(ClusterResult)
```




    sklearn.cluster._kmeans.KMeans



### Procedure (Step 3): Evaluate Euclidean distance between cluster centers


```python
print(ClusterResult.cluster_centers_)
centers = np.array(ClusterResult.cluster_centers_)
```

    [[0.18061264 0.78277512]
     [0.21763993 0.24382385]]



```python
x1 = (centers[0,0])
y1 = (centers[0,1])
x2 = (centers[1,0])
y2 = (centers[1,1])

print(x1,y1,x2,y2)
```

    0.1806126413727199 0.7827751196172248 0.21763992648000635 0.24382384532760482



```python
# Sean's simple Euclidean distance function to calculate the distance between two cluster centers

# Calculate Euclidean distance from above data using the 'math' module  
import math

a = x2 - x1
b = y2 - y1
e_dist = math.sqrt((a**2) + (b**2))

print("The Euclidean distance between the two cluster centers is", e_dist)
```

    The Euclidean distance between the two cluster centers is 0.5402217099495553



```python
# Now let's plot the results

fig, ax = plt.subplots()
plt.title('k means centroids')
plt.xlim([0, 1])
plt.ylim([0, 1])
ax.set_xlabel('Salary', 
               fontweight ='bold')
ax.set_ylabel('Absences', 
               fontweight ='bold')

plt.scatter(centers[:,0], centers[:,1], marker="x", color='r')
plt.show()
```


    
![png](section2_clustering_files/section2_clustering_16_0.png)
    


## Results & Discussion

Given the Centroid plot above the results of our clustering analysis seem to suggest, based on the simple k=2 model when applied to the given HR data: employees who make slightly less will tend to be absent more. The choice of which number is assigned to k depends on the specific context. However. as we see above we can easily change the value for business situations where we may derive additional insights from segmenting further. In some cases, additional qualitative information may be helpful to confirm this initial insight, but this is not a suprising result. An interesting aspect to this insight at first glance is how close the two centroids are on the x-axis (salary), but how far they are on the y axis (absences). This phenomenon could be hypotetically attributed to a now data-driven claim that people who make slightly more tend to be absent less frequently, while people who make slightly less tend to be less motivated or have other circustance that lead to more frequent absences.
