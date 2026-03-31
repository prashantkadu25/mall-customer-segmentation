import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

st.title("🛍️ Mall Customer Segmentation")

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    # Select features
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow Method
    st.subheader("📉 Elbow Method")
    wcss = []
    k_range = range(1, 11)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=20, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    fig, ax = plt.subplots()
    ax.plot(k_range, wcss, marker='o')
    ax.set_xlabel('Number of Clusters')
    ax.set_ylabel('WCSS')
    ax.set_title('Elbow Method')
    st.pyplot(fig)

    # Choose K
    k = st.slider("Select number of clusters", 2, 10, 5)

    # Train model
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=20, n_init=10)
    y_kmeans = kmeans.fit_predict(X_scaled)

    df['Cluster'] = y_kmeans

    # Show clustered data
    st.subheader("📌 Clustered Data")
    st.write(df.head())

    # Visualization
    st.subheader("📍 Customer Segments")
    fig2, ax2 = plt.subplots()

    scatter = ax2.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=y_kmeans
    )

    ax2.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=200,
        c='red',
        label='Centroids'
    )

    ax2.set_xlabel('Income (scaled)')
    ax2.set_ylabel('Spending Score (scaled)')
    ax2.legend()

    st.pyplot(fig2)