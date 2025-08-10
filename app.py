# -----------------------------------------------------------------
# V7.1: "The Analyst" - UI Fix for Text Visibility
# - Corrected CSS to ensure checkbox labels in the sidebar are white.
# -----------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from kneed import KneeLocator # New import for finding the elbow

# --- App Configuration ---
st.set_page_config(
    page_title="CustomerLens Pro | The Analyst",
    page_icon="🤖",
    layout="wide"
)

# --- V6.2 "Neon Pulse" Theme ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
    html, body, [class*="st-"], [class*="css-"] {
        font-family: 'Poppins', sans-serif;
    }
    .main .block-container, [data-testid="stSidebar"] {
        background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
        color: #EAECEE;
    }
    /* --- MODIFIED SECTION --- */
    /* This rule now specifically targets checkbox labels and sets color to pure white */
    .st-emotion-cache-1629p8f, .st-emotion-cache-1y4p8pa, label, .stSlider, .stMultiSelect, [data-testid="stNumberInput"], [data-testid="stCheckbox"] > label p {
        color: #FFFFFF !important;
    }
    /* --- END MODIFIED SECTION --- */
    [data-testid="stSidebar"] { border-right: 1px solid #5DADE2; }
    h1, h2, h3 { color: #BFFF00; }
    [data-testid="stMetricValue"] { color: #00BFFF; }
    .stButton>button {
        border: 2px solid #BFFF00; background-color: transparent; color: #BFFF00;
        padding: 0.5em 1em; border-radius: 0.5em; font-size: 1em;
        font-weight: 600; transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        transform: scale(1.05); background-color: #BFFF00; color: #0f2027;
        box-shadow: 0 0 15px #BFFF00;
    }
</style>
""", unsafe_allow_html=True)


# --- Sidebar for Configuration ---
with st.sidebar:
    st.title("🤖 CustomerLens Analyst")
    st.markdown("---")
    
    st.header("1. Dataset Configuration")
    st.caption("Use these sliders to generate a synthetic customer dataset to analyze.")
    num_customers = st.slider("Number of Customers", 100, 1000, 200, 50)
    age_range = st.slider("Age Range", 18, 80, (20, 70))
    income_range = st.slider("Annual Income Range (₹ Lakhs)", 1.0, 30.0, (3.0, 25.0))
    score_range = st.slider("Spending Score Range", 1, 100, (20, 90))
    random_seed = st.number_input("Random Seed", value=42, help="Changing this seed will generate a new set of random customers.")

    st.markdown("---")
    st.header("2. Clustering Configuration")
    st.caption("Select the features to use for clustering and the number of clusters (K).")
    features_to_cluster = st.multiselect(
        "Select Features for Clustering",
        options=['Age', 'Annual_Income_Lakhs', 'Spending_Score'],
        default=['Annual_Income_Lakhs', 'Spending_Score']
    )
    k_value = st.slider("Custom K Value", min_value=2, max_value=10, value=5, key="k_slider")

    st.markdown("---")
    st.header("3. Analysis Options")
    st.caption("Choose which analytical components to display on the dashboard.")
    show_raw_data = st.checkbox("Show Raw Data Table", value=False)
    show_summary = st.checkbox("Show Statistical Summary", value=True)
    show_corr = st.checkbox("Show Correlation Matrix", value=True)
    show_elbow = st.checkbox("Show Elbow Method Plot", value=True)


# --- Data Generation (Cached for performance) ---
@st.cache_data
def generate_data(num, age, income, score, seed):
    np.random.seed(seed)
    data = {
        'Age': np.random.randint(age[0], age[1] + 1, num),
        'Annual_Income_Lakhs': np.round(np.random.uniform(income[0], income[1], num), 1),
        'Spending_Score': np.random.randint(score[0], score[1] + 1, num)
    }
    return pd.DataFrame(data)

# Generate the data based on sidebar configuration
df = generate_data(num_customers, age_range, income_range, score_range, random_seed)

# --- Main Dashboard Display ---
st.title("Interactive Customer Segmentation Dashboard")
st.markdown("Welcome to the CustomerLens Analyst dashboard. This tool uses the **K-Means algorithm** to discover hidden segments in a customer dataset. Use the **Configuration Panel** on the left to generate data and control the analysis.")
st.info("The dashboard is divided into two main sections: **Data Exploration** to understand the data, and **Clustering Analysis** to see the final customer segments.", icon="ℹ️")


st.header("📊 Data Overview & Exploration")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{num_customers}")
col2.metric("Features", f"{len(df.columns)}")
col3.metric("Age Range", f"{age_range[0]} - {age_range[1]}")
col4.metric("Income Range", f"₹{income_range[0]} - ₹{income_range[1]}L")

if show_raw_data:
    st.subheader("Raw Customer Dataset")
    st.dataframe(df)

if show_summary:
    st.subheader("Statistical Summary")
    st.markdown("This table shows descriptive statistics for the generated dataset, like mean, standard deviation, etc.")
    st.dataframe(df.describe())

if show_corr and len(features_to_cluster) > 1:
    st.subheader("Feature Correlation Matrix")
    st.markdown("This heatmap shows how features relate to each other. A value near 1 or -1 indicates a strong correlation.")
    corr = df[features_to_cluster].corr()
    fig_corr, ax_corr = plt.subplots(facecolor='#0f2027')
    ax_corr.set_facecolor('#0f2027')
    sns.heatmap(corr, annot=True, cmap='viridis', ax=ax_corr, cbar_kws={'label': 'Correlation'})
    ax_corr.tick_params(colors='white')
    st.pyplot(fig_corr)

st.header("🎯 Clustering Analysis")

if len(features_to_cluster) < 2:
    st.warning("Please select at least 2 features for clustering.")
else:
    X = df[features_to_cluster]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if show_elbow:
        st.subheader("Elbow Method for Optimal K")
        st.markdown("This plot helps find the best 'K'. The 'elbow' is the point where the rate of decrease in distortion score slows down, suggesting a good trade-off.")
        wcss = []
        for i in range(1, 11):
            kmeans_elbow = KMeans(n_clusters=i, init='k-means++', random_state=random_seed, n_init=10)
            kmeans_elbow.fit(X_scaled)
            wcss.append(kmeans_elbow.inertia_)
        
        fig_elbow, ax_elbow = plt.subplots(facecolor='#0f2027')
        ax_elbow.set_facecolor('#0f2027')
        sns.lineplot(x=range(1, 11), y=wcss, marker='o', ax=ax_elbow, color='#BFFF00')
        ax_elbow.tick_params(colors='white', which='both')
        ax_elbow.set_xlabel('Number of Clusters (K)', color='white')
        ax_elbow.set_ylabel('WCSS (Distortion Score)', color='white')
        
        # --- NEW: Find Optimal K Button ---
        if st.button("Find Optimal K for Me 🤖"):
            kneedle = KneeLocator(range(1, 11), wcss, curve='convex', direction='decreasing')
            optimal_k = kneedle.elbow
            st.success(f"The analysis suggests the optimal number of clusters is **{optimal_k}**.")
            st.balloons()
            # You could optionally update the slider's value here if desired
            # st.session_state.k_slider = optimal_k

        st.pyplot(fig_elbow)

    kmeans = KMeans(n_clusters=k_value, init='k-means++', random_state=random_seed, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    st.subheader("Cluster Visualization")
    st.markdown("This plot shows the final customer segments. Each color represents a different group.")
    hover_data = ['Age', 'Annual_Income_Lakhs', 'Spending_Score']
    
    color_scale = "Viridis"
    if len(features_to_cluster) == 2:
        fig_clusters = px.scatter(df, x=features_to_cluster[0], y=features_to_cluster[1], color='Cluster',
                                color_continuous_scale=color_scale, title='2D Customer Segments',
                                hover_data=hover_data, template='plotly_dark')
    elif len(features_to_cluster) == 3:
        fig_clusters = px.scatter_3d(df, x=features_to_cluster[0], y=features_to_cluster[1], z=features_to_cluster[2],
                                color='Cluster', color_continuous_scale=color_scale,
                                title='3D Customer Segments', hover_data=hover_data, template='plotly_dark')
    
    st.plotly_chart(fig_clusters, use_container_width=True)
    
    # --- NEW: In-depth Analysis with Tabs ---
    st.subheader("In-Depth Cluster Analysis")
    tab1, tab2, tab3, tab4 = st.tabs(["Cluster Profiles", "Cluster Size", "Feature Distribution", "Data View"])

    with tab1:
        st.markdown("This table shows the average characteristics of each customer segment.")
        cluster_summary = df.groupby('Cluster')[features_to_cluster].mean().round(2)
        st.dataframe(cluster_summary)
        
        st.markdown("**Cluster Personas:**")
        for i, row in cluster_summary.iterrows():
            income = row['Annual_Income_Lakhs']
            score = row['Spending_Score']
            
            if income > income_range[0] + 0.66 * (income_range[1] - income_range[0]): income_level = "High Income"
            elif income < income_range[0] + 0.33 * (income_range[1] - income_range[0]): income_level = "Low Income"
            else: income_level = "Mid Income"

            if score > score_range[0] + 0.66 * (score_range[1] - score_range[0]): score_level = "High Spender"
            elif score < score_range[0] + 0.33 * (score_range[1] - score_range[0]): score_level = "Low Spender"
            else: score_level = "Mid Spender"
            
            st.markdown(f"**- Cluster {i}:** The *{income_level}, {score_level}s*.")
    
    with tab2:
        st.markdown("This chart shows the number of customers in each segment.")
        cluster_counts = df['Cluster'].value_counts().reset_index()
        cluster_counts.columns = ['Cluster', 'Number of Customers']
        fig_counts = px.bar(cluster_counts, x='Cluster', y='Number of Customers', color='Cluster',
                                template='plotly_dark', title='Customer Count per Cluster')
        st.plotly_chart(fig_counts, use_container_width=True)
        
    with tab3:
        st.markdown("These plots show how the values for each feature are distributed within each cluster.")
        for feature in features_to_cluster:
            fig_dist = px.box(df, x='Cluster', y=feature, color='Cluster',
                                template='plotly_dark', title=f'Distribution of {feature} by Cluster')
            st.plotly_chart(fig_dist, use_container_width=True)
    
    with tab4:
        st.markdown("View the full dataset with the assigned cluster for each customer.")
        st.dataframe(df)

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
       label="Download Segmented Data as CSV",
       data=csv,
       file_name=f'customer_segments_K{k_value}.csv',
       mime='text/csv',
    )
