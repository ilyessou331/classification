import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

st.set_page_config(
    page_title="No-Code Machine Learning App",
    page_icon="🌸",
    layout="wide"
)

st.title("🌸 Interactive No-Code Machine Learning App")
st.markdown("""
Welcome! This web application allows non-coders to train machine learning models and make predictions with simple clicks. 
Upload a CSV dataset (like the **Iris dataset**), explore the data, train classification algorithms, evaluate their performance, and test new samples!
""")

# Sidebar - File Upload
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

# Target species mapping for Iris dataset default display
SPECIES_MAP = {0: "Iris Setosa", 1: "Iris Versicolor", 2: "Iris Virginica"}

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.success("File uploaded successfully!")
else:
    st.info("No file uploaded yet. Loading sample Iris dataset format by default (or upload your own CSV in the sidebar).")
    # Generate default Iris dataset if no file uploaded
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    df.columns = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
        "target"
    ]

# Tabs for workflow
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview & EDA", "⚙️ Model Training", "📈 Performance & Evaluation", "🔮 Predict New Sample"])

with tab1:
    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Dataset Summary & Info**")
        st.write(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
        st.write("Missing Values:")
        st.dataframe(df.isnull().sum().to_frame(name="Missing Count"))
        
    with col2:
        st.write("**Statistical Summary**")
        st.dataframe(df.describe())
        
    st.subheader("Correlation Matrix")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="viridis", ax=ax)
        st.pyplot(fig)

with tab2:
    st.subheader("Select Target & Model Hyperparameters")
    
    col1, col2 = st.columns(2)
    with col1:
        target_col = st.selectbox("Select Target Variable (Output)", df.columns, index=len(df.columns)-1)
        feature_cols = [col for col in df.columns if col != target_col]
        selected_features = st.multiselect("Select Feature Variables (Inputs)", feature_cols, default=feature_cols)
        
        test_size = st.slider("Test Set Split Size (%)", min_value=10, max_value=50, value=33, step=1) / 100.0
        random_state = st.number_input("Random State (Seed)", value=42, step=1)
        use_scaling = st.checkbox("Apply Standard Scaling to Features", value=False)
        
    with col2:
        st.markdown("**Algorithms Configuration**")
        algo_choice = st.selectbox(
            "Choose Machine Learning Algorithm",
            ["Decision Tree Classifier", "Logistic Regression", "K-Nearest Neighbors (KNN)"]
        )
        
        # Model specific hyperparameter choices
        if algo_choice == "Decision Tree Classifier":
            criterion = st.selectbox("Criterion", ["entropy", "gini"])
            max_depth = st.slider("Max Depth", min_value=1, max_value=10, value=3)
            model = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, random_state=int(random_state))
            
        elif algo_choice == "Logistic Regression":
            c_val = st.number_input("Regularization Parameter (C)", value=1.0, step=0.1)
            max_iter = st.number_input("Max Iterations", value=200, step=10)
            model = LogisticRegression(C=c_val, max_iter=int(max_iter), random_state=int(random_state))
            
        elif algo_choice == "K-Nearest Neighbors (KNN)":
            n_neighbors = st.slider("Number of Neighbors (K)", min_value=1, max_value=15, value=5)
            weights = st.selectbox("Weights", ["uniform", "distance"])
            model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)

    if st.button("🚀 Train Model", type="primary"):
        if not selected_features:
            st.error("Please select at least one feature column for training.")
        else:
            X = df[selected_features]
            y = df[target_col]
            
            # Encode target if categorical
            if y.dtype == 'object':
                le = LabelEncoder()
                y = le.fit_transform(y)
                st.session_state['label_encoder'] = le
            else:
                st.session_state['label_encoder'] = None
                
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=int(random_state)
            )
            
            scaler = None
            if use_scaling:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
                
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            
            # Save results in session_state
            st.session_state['trained_model'] = model
            st.session_state['scaler'] = scaler
            st.session_state['feature_cols'] = selected_features
            st.session_state['target_col'] = target_col
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test
            st.session_state['y_pred'] = y_pred
            st.session_state['algo_name'] = algo_choice
            st.session_state['model_trained'] = True
            
            st.success(f"Successfully trained {algo_choice}!")

with tab3:
    if st.session_state.get('model_trained', False):
        st.subheader(f"Evaluation Metrics: {st.session_state['algo_name']}")
        
        y_test = st.session_state['y_test']
        y_pred = st.session_state['y_pred']
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy Score", f"{acc:.4f}")
        col2.metric("Precision Score (Weighted)", f"{prec:.4f}")
        col3.metric("Recall Score (Weighted)", f"{rec:.4f}")
        
        st.markdown("---")
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        st.pyplot(fig_cm)
    else:
        st.info("Please train a model in the '⚙️ Model Training' tab first to view evaluation metrics.")

with tab4:
    if st.session_state.get('model_trained', False):
        st.subheader("Predict Target for a New Feature Sample")
        st.markdown("Adjust feature values below to get real-time classification predictions:")
        
        features = st.session_state['feature_cols']
        input_data = {}
        
        cols = st.columns(min(len(features), 4))
        for idx, feat in enumerate(features):
            col = cols[idx % 4]
            min_val = float(df[feat].min()) if feat in df.columns else 0.0
            max_val = float(df[feat].max()) if feat in df.columns else 10.0
            mean_val = float(df[feat].mean()) if feat in df.columns else 5.0
            
            input_data[feat] = col.number_input(
                f"{feat}",
                min_value=min_val - 2.0,
                max_value=max_val + 2.0,
                value=mean_val,
                step=0.1
            )
            
        if st.button("🔮 Predict", type="primary"):
            sample_df = pd.DataFrame([input_data])
            
            scaler = st.session_state['scaler']
            model = st.session_state['trained_model']
            
            if scaler is not None:
                sample_scaled = scaler.transform(sample_df)
                prediction = model.predict(sample_scaled)[0]
            else:
                prediction = model.predict(sample_df)[0]
                
            le = st.session_state['label_encoder']
            if le is not None:
                pred_label = le.inverse_transform([prediction])[0]
            elif prediction in SPECIES_MAP and st.session_state['target_col'] == "target":
                pred_label = f"{prediction} ({SPECIES_MAP[prediction]})"
            else:
                pred_label = str(prediction)
                
            st.success(f"### Predicted Result: **{pred_label}**")
    else:
        st.info("Please train a model in the '⚙️ Model Training' tab first to enable predictions.")
