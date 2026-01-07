#!/usr/bin/env python
# coding: utf-8

# In[1]:


# import libraries

import pandas as pd
import numpy as np
from sklearn.manifold import TSNE 
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# In[2]:


# read data
iris = pd.read_csv("iris.txt", sep = ' ', header = None)
starlight = pd.read_csv("StarLightCurves.csv", header = None)


# In[3]:


# Normalize and dimensionality reduction

from sklearn.decomposition import PCA
def preProcess(data):
    if hasattr(data,"values"):
        data=data.values
    data = normalize(data)
    n_features=data.shape[1]
    n_components= min(100,n_features)
    
    pca = PCA (n_components=n_components, random_state=0)
    reduced_data= pca.fit_transform(data)
    
    return reduced_data


# In[4]:


data_images = preProcess(starlight)
data_iris = preProcess(iris)


# In[5]:


# Implement the KMeans clustering 
import random

class KMeans:
    
    def __init__(self, k=3, return_sse = False):
        self.k = k
        self.return_sse = return_sse 
        
    def fit_predict(self, data):
        self.data = data
        
        # Initialize the centroids 
        self.centroids = self.initialize_centroids()
        
        while True:
            
            ''' After initializing the centroids, calculate the distance of each sample/row to the centroids
                For every row/sample you should get three distances, one for each centroid'''
            
            distances = self.distances()
            
            # Assign each data point to the cluster represented by the index of its nearest centroid.

            # Determine the index of the centroid with the minimum distance.
            self.cluster_indices=[]
          
            for row in distances:
                cluster_id= np.argmin(row)
                self.cluster_indices.append(cluster_id)
            self.cluster_indices = np.array(self.cluster_indices)
                
            
            
            self.old_centroids = self.centroids.copy()
            
            
            # Update each centroid by computing the mean of the data points assigned to its cluster.
            for i in range(self.k):
                indexes= np.where(self.cluster_indices==i)[0]
                 # mean of the data points in cluster i
                if len(indexes)>0:
                    self.centroids[i] = np.mean(self.data[indexes],axis=0)
                    
                
             
            ''' Compare whether the old centroids and newly computed centroids are equal, 
            if they are equal terminate the algorithm '''
            # compare here
            if np.allclose(self.old_centroids, self.centroids):
                break
            
        
        
        if self.return_sse:
            sse = self.compute_sse()

            return sse
        
        return self.cluster_indices
    
    
    
    
    # This method initializes the centroids
    def initialize_centroids(self):
        # initialize centroids using self.data and self.k
        number_sampels= self.data.shape[0]
        random_indices= np.random.choice(number_sampels,self.k,replace=False)
        centroids= self.data[random_indices]
        
        return centroids

    def initialize_centroids(self):
        n = self.data.shape[0]
        centroids = []
    
        # pick first centroid
        first = np.random.choice(n)
        centroids.append(self.data[first])
    
        # pick remaining k-1 centroids
        for _ in range(1, self.k):
            dist_sq = []
            for x in self.data:
                d = np.min([np.sum((x - c)**2) for c in centroids])
                dist_sq.append(d)
            dist_sq = np.array(dist_sq)
            probs = dist_sq / dist_sq.sum()
            idx = np.random.choice(n, p=probs)
            centroids.append(self.data[idx])
    
        return np.array(centroids)

    
    
    
    # This method calculates the distance
    def distances(self):
        distances=[]
        # caulcuate distance using self.data and self.centroids
        for point in self.data:
            row=[]
            
            for centroid in self.centroids:
                d= np.sqrt(np.sum((point-centroid)**2))
                row.append(d)
                
            distances.append(row)
        return distances
     
        
    
    # Compute SSE (Sum of Squared Errors) (Use can implement any objective function of your choice)
    def compute_sse(self):
                # compute sse using self.data, self.cluster_indices, self.k (refer to the formula mentioned in KMeans slides)
        sse=0.0
        dists= self.distances()
        for i in range(self.k):
            indexes= np.where(self.cluster_indices==i)[0]

            for index in indexes:
                d= dists[index][i]
                sse+=d*d
            
       
        return sse


# In[6]:


def plot_sse(sse, K):
     # plot of objective function (y-axis) vs. value of K increasing from 2 to 20 in steps of 2 (x-axis)
    plt.plot(K,sse)
    plt.title("SSE and K")
    plt.xlabel("K")
    plt.ylabel("SSE")
    plt.show()

  
    


# # Objective function vs K for Iris

# In[7]:


K = [i for i in range(1,11)]
sse = []
for k in K:
    model = KMeans(k = k, return_sse = True)
    sse.append(model.fit_predict(data_iris))
    
plot_sse(sse, K)


# # Make cluster assignments for Iris data

# In[8]:


# Initialize KMeans class with k = 3 and get the clusters
my_KMeans= KMeans(k=3,return_sse=False)
# Write the clusters to .txt file and upload the file to miner
labels= my_KMeans.fit_predict(data_iris)
labels= np.array(labels)
np.savetxt("iris_clusters.txt", labels, fmt="%d")


# # Objective function vs K for Startlight data

# In[9]:


K = [i for i in range(2,21, 2)]
sse = []
for k in K:
    model = KMeans(k = k, return_sse = True)
    sse.append(model.fit_predict(data_images))

plot_sse(sse, K)


# # Make cluster assignments for Starlight data

# In[10]:


# Initialize KMeans class with k = 3 and get the clusters
startlight_KMeans= KMeans()
startlight_labels= startlight_KMeans.fit_predict(data_images)
startlight_labels= np.array(startlight_labels)
np.savetxt("startLight_cluster.txt", startlight_labels,fmt="%d")

# Write the clusters to .txt file and upload the file to miner


# In[13]:


centroids= startlight_KMeans.centroids
print(centroids.shape)
for i in range(3):
    plt.figure(figsize=(8,3))
    plt.plot(centroids[i])
    plt.title(f"Centroid {i+1}")
    plt.xlabel("PCA component index")
    plt.ylabel("Component value")
    plt.show()


# In[14]:


Ks = list(range(1, 11))
sses = []

for k in Ks:
    model = KMeans(k=k)
    model.fit_predict(data_images)        
    sse = model.compute_sse()        
    sses.append(sse)

plt.figure(figsize=(6,4))
plt.plot(Ks, sses, marker='o')
plt.xlabel("K")
plt.ylabel("SSE")
plt.title("SSE vs K")
plt.grid(True)
plt.show()


# In[ ]:




