import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Set page title and description
st.title("Crop pH Value Suggester")
st.write("This application suggests optimal pH values for different crops using a machine learning model.")
st.write("Select a crop and soil type from the dropdowns below and click the button to get the recommended pH value for optimal growth.")

# Create hardcoded dataset with crops, soil types, and their optimal pH values
@st.cache_data
def create_dataset():
    """Create and return the crop pH dataset with soil type information"""
    # Expanded dataset with different soil types for each crop
    crop_data = []
    
    # Base crop data with different soil type variations
    base_crops = {
        'Corn': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1},
        'Wheat': {'Clay': 6.7, 'Loam': 6.5, 'Sandy': 6.3, 'Silt': 6.6},
        'Tomatoes': {'Clay': 6.7, 'Loam': 6.5, 'Sandy': 6.3, 'Silt': 6.6},
        'Potatoes': {'Clay': 5.7, 'Loam': 5.5, 'Sandy': 5.3, 'Silt': 5.6},
        'Soybeans': {'Clay': 6.4, 'Loam': 6.2, 'Sandy': 6.0, 'Silt': 6.3},
        'Rice': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1},
        'Carrots': {'Clay': 6.5, 'Loam': 6.3, 'Sandy': 6.1, 'Silt': 6.4},
        'Lettuce': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1},
        'Onions': {'Clay': 6.4, 'Loam': 6.2, 'Sandy': 6.0, 'Silt': 6.3},
        'Peppers': {'Clay': 6.7, 'Loam': 6.5, 'Sandy': 6.3, 'Silt': 6.6},
        'Beans': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1},
        'Peas': {'Clay': 7.0, 'Loam': 6.8, 'Sandy': 6.6, 'Silt': 6.9},
        'Spinach': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1},
        'Broccoli': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1},
        'Cabbage': {'Clay': 6.2, 'Loam': 6.0, 'Sandy': 5.8, 'Silt': 6.1}
    }
    
    # Create expanded dataset
    for crop, soil_ph in base_crops.items():
        for soil_type, ph_value in soil_ph.items():
            crop_data.append({
                'crop': crop,
                'soil_type': soil_type,
                'pH': ph_value
            })
    
    return pd.DataFrame(crop_data)

# Create and train multiple machine learning models
@st.cache_resource
def train_models():
    """Create and train multiple ML models with crop and soil type features"""
    # Get the dataset
    df = create_dataset()
    
    # Prepare features and target
    crop_encoder = LabelEncoder()
    soil_encoder = LabelEncoder()
    
    # Encode categorical features
    crop_encoded = crop_encoder.fit_transform(df['crop'])
    soil_encoded = soil_encoder.fit_transform(df['soil_type'])
    
    # Combine features
    X = np.column_stack((crop_encoded, soil_encoded))
    y = df['pH'].values
    
    # Create and train multiple models
    models = {
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X, y)
        trained_models[name] = model
    
    return trained_models, crop_encoder, soil_encoder, df

# Load the models and data
models, crop_encoder, soil_encoder, crop_df = train_models()

# Create the user interface
st.subheader("Select Crop and Soil Type")

# Create two columns for inputs
col1, col2 = st.columns(2)

with col1:
    # Dropdown for crop selection
    selected_crop = st.selectbox(
        "Choose a crop:",
        options=sorted(crop_df['crop'].unique().tolist()),
        help="Select the crop for which you want to get the pH recommendation"
    )

with col2:
    # Dropdown for soil type selection
    selected_soil = st.selectbox(
        "Choose soil type:",
        options=sorted(crop_df['soil_type'].unique().tolist()),
        help="Select your soil type for more accurate pH recommendations"
    )

# Model selection
st.subheader("Model Selection")
selected_model = st.selectbox(
    "Choose prediction model:",
    options=list(models.keys()),
    help="Select the machine learning model for pH prediction"
)

# Button to get pH suggestion
if st.button("Get pH Suggestion", type="primary"):
    try:
        # Encode the selected crop and soil type
        crop_encoded = crop_encoder.transform([selected_crop])[0]
        soil_encoded = soil_encoder.transform([selected_soil])[0]
        
        # Combine features
        features = np.array([[crop_encoded, soil_encoded]])
        
        # Make predictions with selected model
        model = models[selected_model]
        predicted_ph = model.predict(features)[0]
        
        # Calculate prediction range for ensemble models
        if selected_model == 'Random Forest':
            # Get predictions from all trees for confidence interval
            tree_predictions = [tree.predict(features)[0] for tree in model.estimators_]
            confidence_lower = np.percentile(tree_predictions, 25)
            confidence_upper = np.percentile(tree_predictions, 75)
            
            st.success(f"🌱 **Recommended pH for {selected_crop} in {selected_soil} soil:** {predicted_ph:.1f}")
            st.info(f"📊 **Prediction Range:** {confidence_lower:.1f} - {confidence_upper:.1f} (25th-75th percentile)")
        else:
            st.success(f"🌱 **Recommended pH for {selected_crop} in {selected_soil} soil:** {predicted_ph:.1f}")
        
        # Additional information
        st.info(f"The optimal pH for {selected_crop} in {selected_soil} soil is around {predicted_ph:.1f}. " +
                "Soil type affects nutrient availability and pH buffering capacity.")
        
        # Compare with other models
        st.subheader("Model Comparison")
        comparison_data = []
        for model_name, model_obj in models.items():
            pred = model_obj.predict(features)[0]
            comparison_data.append({'Model': model_name, 'pH Prediction': round(pred, 2)})
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, width='stretch')
        
        # Store prediction for potential export
        if 'predictions' not in st.session_state:
            st.session_state.predictions = []
        
        prediction_record = {
            'Crop': selected_crop,
            'Soil Type': selected_soil,
            'Model Used': selected_model,
            'pH Prediction': round(predicted_ph, 2),
            'Timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        st.session_state.predictions.append(prediction_record)
        
    except Exception as e:
        st.error(f"An error occurred while predicting pH: {str(e)}")

# Data Visualization Section
st.subheader("📊 Data Visualization")

# Create tabs for different visualizations
tab1, tab2, tab3 = st.tabs(["pH Distribution", "Crop-Soil Matrix", "About pH Values"])

with tab1:
    st.write("**pH Distribution by Crop**")
    fig, ax = plt.subplots(figsize=(12, 6))
    crop_ph_data = crop_df.groupby('crop')['pH'].agg(['mean', 'min', 'max']).reset_index()
    
    x_pos = np.arange(len(crop_ph_data))
    ax.bar(x_pos, crop_ph_data['mean'], alpha=0.7, color='skyblue', label='Average pH')
    ax.errorbar(x_pos, crop_ph_data['mean'], 
                yerr=[crop_ph_data['mean'] - crop_ph_data['min'], 
                      crop_ph_data['max'] - crop_ph_data['mean']], 
                fmt='o', color='red', capsize=3, label='Min-Max Range')
    
    ax.set_xlabel('Crops')
    ax.set_ylabel('pH Value')
    ax.set_title('pH Distribution Across Different Crops')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(crop_ph_data['crop'], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)
    plt.close()

with tab2:
    st.write("**pH Values: Crop vs Soil Type Matrix**")
    # Create a pivot table for the heatmap
    pivot_data = crop_df.pivot(index='crop', columns='soil_type', values='pH')
    
    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(pivot_data, annot=True, cmap='RdYlBu_r', center=6.5, 
                fmt='.1f', cbar_kws={'label': 'pH Value'}, ax=ax)
    ax.set_title('pH Values by Crop and Soil Type')
    ax.set_xlabel('Soil Type')
    ax.set_ylabel('Crop')
    
    st.pyplot(fig)
    plt.close()

with tab3:
    st.write("""
    **pH Scale:** The pH scale ranges from 0 to 14, where:
    - pH < 7 is acidic
    - pH = 7 is neutral  
    - pH > 7 is alkaline

    **Soil Types:**
    - **Clay:** Heavy soil with good nutrient retention but poor drainage
    - **Loam:** Balanced soil with good drainage and nutrient retention
    - **Sandy:** Light soil with excellent drainage but lower nutrient retention
    - **Silt:** Fine-textured soil with good water retention

    Most crops prefer slightly acidic to neutral soil (pH 6.0-7.0) for optimal nutrient availability.
    Soil type affects pH buffering capacity and nutrient availability patterns.
    """)

# Export functionality and dataset view
st.subheader("💾 Export & Data")

col1, col2 = st.columns(2)

with col1:
    # Export predictions
    if 'predictions' in st.session_state and st.session_state.predictions:
        predictions_df = pd.DataFrame(st.session_state.predictions)
        csv_data = predictions_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Predictions CSV",
            data=csv_data,
            file_name=f"crop_ph_predictions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No predictions to export yet. Make some predictions first!")

with col2:
    # Export training dataset
    csv_data = crop_df.to_csv(index=False)
    st.download_button(
        label="📊 Download Training Dataset CSV",
        data=csv_data,
        file_name="crop_ph_training_dataset.csv",
        mime="text/csv"
    )

# Show recent predictions
if 'predictions' in st.session_state and st.session_state.predictions:
    st.subheader("Recent Predictions")
    recent_df = pd.DataFrame(st.session_state.predictions[-5:])  # Show last 5 predictions
    st.dataframe(recent_df, width='stretch')

# Show the dataset used for training
with st.expander("View Training Dataset"):
    st.write("This model was trained on the following crop pH data with soil type information:")
    st.dataframe(crop_df, width='stretch')
    
    # Show some basic statistics
    st.write("**Dataset Statistics:**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(crop_df))
    with col2:
        st.metric("Unique Crops", crop_df['crop'].nunique())
    with col3:
        st.metric("Soil Types", crop_df['soil_type'].nunique())
    with col4:
        st.metric("pH Range", f"{crop_df['pH'].min():.1f} - {crop_df['pH'].max():.1f}")