# ================================
# File: app.py
# Purpose: Interactive Accident Severity Prediction App
# ================================

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import plotly.express as px

# ===== Load model =====
MODEL_PATH = "model_pipeline.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Indian Road Accident Analysis", layout="wide", page_icon="🚦")

# ===== Header =====
st.title("🚗 Indian Road Accident Severity Predictor")
st.markdown("### Predict the **severity of an accident** based on road, weather, and driver conditions.")

# Add About section in sidebar
with st.sidebar:
    with st.expander("ℹ️ About", expanded=False):
        st.markdown("""
        ### About this App
        
        This application uses machine learning to predict the severity of road accidents in India based on various factors. 
        
        #### 🎯 Purpose
        - Predict accident severity (Minor/Serious/Fatal)
        - Analyze accident patterns and risk factors
        - Provide safety recommendations
        - Help in accident prevention planning
        
        #### 📊 Features
        - Real-time severity prediction
        - Risk factor analysis
        - Interactive data visualization
        - Pattern recognition
        - Safety recommendations
        
        #### 🤖 Model Details
        - Algorithm: Random Forest Classifier
        - Training Data: Historical accident records
        - Key Features: Weather, road conditions, time, location
        - Regular updates based on user feedback
        
        #### 💡 How to Use
        1. Input accident details in the sidebar
        2. Click 'Predict' for severity assessment
        3. Upload data for detailed analysis
        4. Explore visualizations and insights
        
        #### 🔒 Privacy
        - No personal data is stored
        - All predictions are made locally
        - Feedback is anonymized
        
        #### 👥 Contributors
        - Data Scientists
        - Traffic Safety Experts
        - ML Engineers
        
        #### 📫 Support
        For issues or suggestions, please use the feedback form in the analysis section.
        
        #### 🔄 Version
        Current Version: 1.0.0 (October 2025)
        """)

st.markdown("---")

# ===== User Input Form =====
st.sidebar.header("🧾 Input Accident Details")

def user_input():
    # Common lists from dataset analysis
    states = ['Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh', 
             'Delhi', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jammu and Kashmir',
             'Jharkhand', 'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur',
             'Meghalaya', 'Mizoram', 'Nagaland', 'Odisha', 'Punjab', 'Rajasthan', 'Sikkim',
             'Tamil Nadu', 'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal',
             'Chandigarh', 'Puducherry']
    
    cities = ['Bangalore', 'Chennai', 'Mumbai', 'Delhi', 'Kolkata', 'Hyderabad', 'Pune', 
             'Ahmedabad', 'Surat', 'Lucknow', 'Jaipur', 'Nagpur', 'Indore', 'Thane', 
             'Bhopal', 'Visakhapatnam', 'Vadodara', 'Coimbatore', 'Unknown']
    
    road_types = ['National Highway', 'State Highway', 'Urban Road', 'Village Road']
    
    weather_conditions = ['Clear', 'Rainy', 'Foggy', 'Hazy', 'Stormy']
    
    road_conditions = ['Dry', 'Wet', 'Damaged', 'Under Construction']
    
    lighting_conditions = ['Daylight', 'Dawn', 'Dusk', 'Dark']
    
    traffic_controls = ['None', 'Signals', 'Signs', 'Police Checkpost']
    
    location_types = ['Straight Road', 'Curve', 'Intersection', 'Bridge']
    
    vehicle_types = ['Car', 'Truck', 'Two-Wheeler', 'Bus', 'Auto-Rickshaw', 'Cycle', 'Pedestrian']

    # Input Fields with Descriptions
    st.sidebar.markdown("### 📍 Location Information")
    def with_unknown(options):
        return ["Nil/Unknown"] + options

    state = st.sidebar.selectbox("State Name", with_unknown(states), index=None, help="Select the state where the accident occurred")
    city = st.sidebar.selectbox("City Name", with_unknown(cities), index=None, help="Select the city (optional)")

    st.sidebar.markdown("### 📅 Time Information")
    year = st.sidebar.number_input("Year", min_value=2000, max_value=2030, value=2000, help="Enter the year of the accident")
    month = st.sidebar.selectbox("Month", with_unknown(['January','February','March','April','May','June','July','August','September','October','November','December']), index=None, help="Select the month")
    day = st.sidebar.selectbox("Day of Week", with_unknown(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']), index=None, help="Select the day of the week")
    time = st.sidebar.selectbox("Time of Day", with_unknown(lighting_conditions), index=None, help="Select the lighting condition")

    st.sidebar.markdown("### 🚗 Accident Details")
    vehicles = st.sidebar.number_input("Number of Vehicles Involved", min_value=1, max_value=20, value=1, help="Enter the total number of vehicles involved")
    fatalities = st.sidebar.number_input("Number of Fatalities", min_value=0, max_value=20, value=0, help="Enter the number of deaths")
    casualties = st.sidebar.number_input("Number of Casualties", min_value=0, max_value=50, value=0, help="Enter the total number of people injured")

    st.sidebar.markdown("### 🛣️ Road Conditions")
    road_type = st.sidebar.selectbox("Road Type", with_unknown(road_types), index=None, help="Select the type of road")
    weather = st.sidebar.selectbox("Weather Conditions", with_unknown(weather_conditions), index=None, help="Select the weather condition")
    road_condition = st.sidebar.selectbox("Road Condition", with_unknown(road_conditions), index=None, help="Select the condition of the road")
    lighting = st.sidebar.selectbox("Lighting Conditions", with_unknown(lighting_conditions), index=None, help="Select the lighting condition")
    traffic = st.sidebar.selectbox("Traffic Control Presence", with_unknown(traffic_controls), index=None, help="Select the type of traffic control")
    speed = st.sidebar.number_input("Speed Limit (km/h)", min_value=20, max_value=200, value=20, help="Enter the speed limit on the road")

    st.sidebar.markdown("### 👤 Driver Information")
    age = st.sidebar.number_input("Driver Age", min_value=12, max_value=90, value=12, help="Enter the age of the driver")
    gender = st.sidebar.selectbox("Driver Gender", with_unknown(["Male", "Female"]), index=None, help="Select the gender of the driver")
    license_status = st.sidebar.selectbox("Driver License Status", with_unknown(["Valid", "Expired", "None"]), index=None, help="Select the status of the driver's license")
    alcohol = st.sidebar.selectbox("Alcohol Involvement", with_unknown(["No", "Yes"]), index=None, help="Select if alcohol was involved")
    
    st.sidebar.markdown("### 📍 Additional Details")
    location_details = st.sidebar.selectbox("Accident Location Type", with_unknown(location_types), index=None, help="Select the type of location")
    vehicle_type = st.sidebar.selectbox("Vehicle Type Involved", with_unknown(vehicle_types), index=None, help="Select the primary vehicle type")
    data = pd.DataFrame({
        'State Name': [state],
        'City Name': [city],
        'Year': [year],
        'Month': [month],
        'Day of Week': [day],
        'Time of Day': [time],
        'Number of Vehicles Involved': [vehicles],
        'Number of Casualties': [casualties],
        'Number of Fatalities': [fatalities],
        'Weather Conditions': [weather],
        'Road Type': [road_type],
        'Road Condition': [road_condition],
        'Lighting Conditions': [lighting],
        'Traffic Control Presence': [traffic],
        'Speed Limit (km/h)': [speed],
        'Driver Age': [age],
        'Driver Gender': [gender],
        'Driver License Status': [license_status],
        'Alcohol Involvement': [alcohol],
        'Accident Location Details': [location_details],
        'Vehicle Type Involved': [vehicle_type]
    })

    values = {
        'speed': speed,
        'weather': weather,
        'road_condition': road_condition,
        'lighting': lighting,
        'traffic': traffic,
        'alcohol': alcohol,
        'location_details': location_details,
        'license_status': license_status
    }

    # Check for missing or default values
    required_fields = [
        'State Name', 'City Name', 'Year', 'Month', 'Day of Week', 'Time of Day',
        'Number of Vehicles Involved', 'Number of Casualties', 'Number of Fatalities',
        'Weather Conditions', 'Road Type', 'Road Condition', 'Lighting Conditions',
        'Traffic Control Presence', 'Speed Limit (km/h)', 'Driver Age',
        'Driver Gender', 'Driver License Status', 'Alcohol Involvement',
        'Accident Location Details', 'Vehicle Type Involved'
    ]
    # Map column names to their selectbox options (with Nil/Unknown)
    selectbox_options = {
        'State Name': with_unknown(states),
        'City Name': with_unknown(cities),
        'Month': with_unknown(['January','February','March','April','May','June','July','August','September','October','November','December']),
        'Day of Week': with_unknown(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']),
        'Time of Day': with_unknown(lighting_conditions),
        'Weather Conditions': with_unknown(weather_conditions),
        'Road Type': with_unknown(road_types),
        'Road Condition': with_unknown(road_conditions),
        'Lighting Conditions': with_unknown(lighting_conditions),
        'Traffic Control Presence': with_unknown(traffic_controls),
        'Driver Gender': with_unknown(["Male", "Female"]),
        'Driver License Status': with_unknown(["Valid", "Expired", "None"]),
        'Alcohol Involvement': with_unknown(["No", "Yes"]),
        'Accident Location Details': with_unknown(location_types),
        'Vehicle Type Involved': with_unknown(vehicle_types)
    }
    missing = []
    for col in required_fields:
        val = data[col].iloc[0]
        if val is None or val == '' or (isinstance(val, str) and val == 'nan'):
            missing.append(col)
            continue
        # For selectboxes, treat no selection (None) as missing
        if col in selectbox_options:
            if val not in selectbox_options[col]:
                missing.append(col)
                continue
            if val == 'Nil/Unknown':
                continue
        # For numbers, treat min_value as missing if not changed
        if col == 'Year' and val == 2000:
            missing.append(col)
        if col == 'Number of Vehicles Involved' and val == 1:
            missing.append(col)
        if col == 'Speed Limit (km/h)' and val == 20:
            missing.append(col)
        if col == 'Driver Age' and val == 18:
            missing.append(col)
        if col == 'Number of Fatalities' and val == 0:
            # Allow 0 fatalities as valid
            pass
        if col == 'Number of Casualties' and val == 0:
            # Allow 0 casualties as valid
            pass

    return data, values, missing
    import numpy as np
    # Define which columns are categorical and which are numeric
    categorical_cols = [
        'State Name', 'City Name', 'Month', 'Day of Week', 'Time of Day',
        'Weather Conditions', 'Road Type', 'Road Condition', 'Lighting Conditions',
        'Traffic Control Presence', 'Driver Gender', 'Driver License Status',
        'Alcohol Involvement', 'Accident Location Details', 'Vehicle Type Involved'
    ]
    numeric_cols = [
        'Year', 'Number of Vehicles Involved', 'Number of Casualties',
        'Number of Fatalities', 'Speed Limit (km/h)', 'Driver Age'
    ]
    # Replace 'Nil/Unknown' and empty with np.nan for all columns
    for col in data.columns:
        if col in categorical_cols:
            data[col] = data[col].replace({"Nil/Unknown": np.nan, "": np.nan}).astype(str)
        elif col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    # Fill missing values: categorical with 'Unknown', numeric with 0
    for col in data.columns:
        if col in categorical_cols:
            data[col] = data[col].fillna("Unknown").astype(str)
        elif col in numeric_cols:
            data[col] = data[col].fillna(0)
    
    # Store values for risk analysis
    values = {
        'speed': speed,
        'weather': weather,
        'road_condition': road_condition,
        'lighting': lighting,
        'traffic': traffic,
        'alcohol': alcohol,
        'location_details': location_details,
        'license_status': license_status
    }
    
    return data, values

input_df, input_values, missing_fields = user_input()

# ===== Predict =====
if st.button("🚀 Predict Accident Severity"):
    # Allow prediction even if some fields are missing; impute sensible defaults
    if missing_fields:
        st.warning(f"Some fields are missing; prediction will use sensible defaults/imputation. Missing: {', '.join(missing_fields)}")

    # Capture the original user-provided fatalities value (before any imputation)
    try:
        user_provided_fatalities = int(input_df['Number of Fatalities'].iloc[0])
    except Exception:
        user_provided_fatalities = 0

    # Prepare input for model: impute categorical->'Unknown', numeric->median or 0
    input_for_model = input_df.copy()
    categorical_cols = [
        'State Name', 'City Name', 'Month', 'Day of Week', 'Time of Day',
        'Weather Conditions', 'Road Type', 'Road Condition', 'Lighting Conditions',
        'Traffic Control Presence', 'Driver Gender', 'Driver License Status',
        'Alcohol Involvement', 'Accident Location Details', 'Vehicle Type Involved'
    ]
    numeric_cols = [
        'Year', 'Number of Vehicles Involved', 'Number of Casualties',
        'Number of Fatalities', 'Speed Limit (km/h)', 'Driver Age'
    ]

    # Try load sample data for better numeric imputations
    medians = {}
    try:
        sample_df = pd.read_csv('moreinfo.csv')
        for col in numeric_cols:
            if col in sample_df.columns:
                medians[col] = sample_df[col].median()
    except Exception:
        medians = {}

    for col in categorical_cols:
        if col in input_for_model.columns:
            input_for_model[col] = input_for_model[col].replace({None: 'Unknown', '': 'Unknown', 'Nil/Unknown': 'Unknown'})
            input_for_model[col] = input_for_model[col].fillna('Unknown').astype(str)
    for col in numeric_cols:
        if col in input_for_model.columns:
            # Never impute fatalities with dataset median — default to 0 unless user entered a value
            if col == 'Number of Fatalities':
                input_for_model[col] = input_for_model[col].fillna(0)
            elif col in medians and not pd.isna(medians[col]):
                input_for_model[col] = input_for_model[col].fillna(medians[col])
            else:
                if col == 'Year':
                    input_for_model[col] = input_for_model[col].fillna(2024)
                else:
                    input_for_model[col] = input_for_model[col].fillna(0)
            input_for_model[col] = pd.to_numeric(input_for_model[col], errors='coerce').fillna(0)

    # Run prediction
    try:
        prediction = model.predict(input_for_model)[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        prediction = None

    if prediction is not None:
        # Override prediction based on user-provided fatalities only (do not use imputed values)
        # user_provided_fatalities was captured before imputation
        if user_provided_fatalities >= 3:
            prediction = 'Fatal'
        elif user_provided_fatalities >= 1 and prediction == 'Minor':
            prediction = 'Serious'

        st.success(f"### 🧭 Predicted Accident Severity: **{prediction}**")
        if user_provided_fatalities >= 3:
            st.warning("Note: Severity automatically classified as Fatal due to high number of fatalities.")

        # Add risk factors and recommendations based on input_values
        st.markdown("### 🚨 Risk Analysis and Recommendations")
        risk_factors = []
        recommendations = []
        try:
            speed_val = float(input_values.get('speed') or 0)
        except Exception:
            speed_val = 0
        if speed_val > 80:
            risk_factors.append("High Speed Limit")
            recommendations.append("Consider reducing speed, especially during adverse conditions")
        if input_values.get('weather') in ['Rainy', 'Foggy', 'Stormy']:
            risk_factors.append(f"Adverse Weather ({input_values.get('weather')})")
            recommendations.append("Maintain greater following distance and use appropriate lights")
        if input_values.get('road_condition') in ['Wet', 'Damaged', 'Under Construction']:
            risk_factors.append(f"Poor Road Condition ({input_values.get('road_condition')})")
            recommendations.append("Exercise extra caution and reduce speed")
        if input_values.get('lighting') in ['Dusk', 'Dawn', 'Dark']:
            risk_factors.append("Limited Visibility")
            recommendations.append("Ensure proper functioning of all lights and use them appropriately")
        if input_values.get('traffic') == 'None':
            risk_factors.append("No Traffic Control")
            recommendations.append("Approach intersections with extra caution")
        if input_values.get('alcohol') == 'Yes':
            risk_factors.append("Alcohol Involvement")
            recommendations.append("Never drink and drive. Always use a designated driver or ride-sharing service")
        if input_values.get('location_details') in ['Curve', 'Intersection', 'Bridge']:
            risk_factors.append(f"High-Risk Location ({input_values.get('location_details')})")
            recommendations.append("Approach with caution and follow all traffic signs")
        if input_values.get('license_status') != 'Valid':
            risk_factors.append("Invalid/No License")
            recommendations.append("Ensure all drivers have valid licenses and proper training")

        if risk_factors:
            st.markdown("#### 🔍 Identified Risk Factors:")
            for factor in risk_factors:
                st.markdown(f"- {factor}")
        else:
            st.markdown("#### ✅ No Major Risk Factors Identified")

        if recommendations:
            st.markdown("#### 💡 Safety Recommendations:")
            for rec in recommendations:
                st.markdown(f"- {rec}")

        st.markdown("#### 📊 Based on Predicted Severity:")
        if prediction == 'Fatal':
            st.error("This combination of factors indicates a high risk of fatal accidents. Extreme caution is recommended.")
        elif prediction == 'Serious':
            st.warning("This situation shows risk of serious injury. Consider alternative routes or timing.")
        else:
            st.info("While the predicted severity is minor, always maintain safe driving practices.")

# ===== Charts & Visuals (paginated gallery) =====
st.markdown("---")
st.subheader("📊 Accident Insights Dashboard")

uploaded = st.file_uploader("Upload your dataset (CSV) for analysis", type=["csv"]) 
if uploaded is not None:
    df = pd.read_csv(uploaded)

    # Show small overview
    st.markdown("### 📋 Dataset Overview")
    st.dataframe(df.head())

    # Build a list of (title, fig) pairs for available charts
    charts = []

    def safe_append(title, fig):
        try:
            charts.append({'title': title, 'fig': fig})
        except Exception as e:
            # If a chart fails to build, show a small placeholder chart
            charts.append({'title': f"{title} (error)", 'fig': px.scatter(x=[0], y=[0], title=f"{title} (error)")})

    # Severity distribution
    if 'Accident Severity' in df.columns:
        fig = px.histogram(df, x='Accident Severity', color='Accident Severity', title="Distribution of Accident Severity")
        safe_append('Severity Distribution', fig)

        # Severity percentages text chart (bar)
        severity_counts = df['Accident Severity'].value_counts()
        fig = px.bar(x=severity_counts.index, y=severity_counts.values, title='Severity Counts', labels={'x':'Severity','y':'Count'})
        safe_append('Severity Counts', fig)

    # Weather charts
    if 'Weather Conditions' in df.columns:
        fig = px.pie(df, names='Weather Conditions', title="Weather Conditions Distribution")
        safe_append('Weather Distribution', fig)

        if 'Accident Severity' in df.columns:
            weather_severity = pd.crosstab(df['Weather Conditions'], df['Accident Severity'], normalize='index') * 100
            fig = px.bar(weather_severity, title="Accident Severity by Weather Condition", labels={'value':'Percentage','index':'Weather'})
            safe_append('Weather vs Severity', fig)

    # Time charts
    if 'Time of Day' in df.columns:
        time_counts = df['Time of Day'].value_counts()
        fig = px.pie(values=time_counts.values, names=time_counts.index, title='Accidents by Time of Day')
        safe_append('Accidents by Time of Day', fig)

    if 'Day of Week' in df.columns:
        day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        day_counts = df['Day of Week'].value_counts().reindex(day_order).fillna(0)
        fig = px.bar(x=day_counts.index, y=day_counts.values, title='Accidents by Day of Week', labels={'x':'Day','y':'Accidents'})
        safe_append('Accidents by Day of Week', fig)

    # Road and location
    if 'Road Type' in df.columns:
        fig = px.bar(df['Road Type'].value_counts(), title='Accidents by Road Type')
        safe_append('Accidents by Road Type', fig)
        if 'Accident Severity' in df.columns:
            road_severity = pd.crosstab(df['Road Type'], df['Accident Severity'], normalize='index') * 100
            fig = px.bar(road_severity, title='Severity Distribution by Road Type')
            safe_append('Road Type vs Severity', fig)

    if 'Road Condition' in df.columns:
        fig = px.pie(df, names='Road Condition', title='Road Conditions Distribution')
        safe_append('Road Conditions', fig)

    # Casualty charts
    if 'Number of Casualties' in df.columns and 'Number of Fatalities' in df.columns:
        fig = px.box(df, y=['Number of Casualties', 'Number of Fatalities'], title='Distribution: Casualties & Fatalities')
        safe_append('Casualty & Fatality Distribution', fig)

        if 'Accident Severity' in df.columns:
            avg_casualties = df.groupby('Accident Severity')[['Number of Casualties','Number of Fatalities']].mean()
            fig = px.bar(avg_casualties, title='Average Casualties by Severity')
            safe_append('Avg Casualties by Severity', fig)

    # Model correlation (if severity present)
    if 'Accident Severity' in df.columns:
        df_encoded = df.copy()
        for column in df_encoded.columns:
            if df_encoded[column].dtype == 'object':
                df_encoded[column] = pd.factorize(df_encoded[column])[0]
        if 'Accident Severity' in df_encoded.columns:
            correlations = df_encoded.corr()['Accident Severity'].sort_values(ascending=False)
            corr_df = correlations.reset_index()
            corr_df.columns = ['feature','corr']
            fig = px.bar(corr_df.head(10), x='feature', y='corr', title='Top 10 Correlations with Severity')
            safe_append('Top Correlations with Severity', fig)

    # Setup pagination / gallery state
    if 'chart_page' not in st.session_state:
        st.session_state.chart_page = 0
    if 'charts_per_page' not in st.session_state:
        st.session_state.charts_per_page = 3

    total = len(charts)
    per_page = st.sidebar.selectbox('Charts per page', [3,6,9], index=0)
    st.session_state.charts_per_page = per_page
    pages = max(1, (total + per_page - 1) // per_page)

    col_controls = st.columns([1,1,3])
    with col_controls[0]:
        if st.button('Prev'):
            st.session_state.chart_page = max(0, st.session_state.chart_page - 1)
    with col_controls[1]:
        if st.button('Next'):
            st.session_state.chart_page = min(pages - 1, st.session_state.chart_page + 1)
    with col_controls[2]:
        st.markdown(f"**Page {st.session_state.chart_page+1} / {pages}**")

    show_all = st.checkbox('Show all charts (disable pagination)')

    # Determine which charts to show
    if show_all:
        start_idx = 0
        end_idx = total
    else:
        start_idx = st.session_state.chart_page * per_page
        end_idx = min(total, start_idx + per_page)

    # Display charts in rows of 3
    visible = charts[start_idx:end_idx]
    for i in range(0, len(visible), 3):
        row = visible[i:i+3]
        cols = st.columns(3)
        for c, chart in zip(cols, row):
            with c:
                st.markdown(f"#### {chart['title']}")
                st.plotly_chart(chart['fig'], use_container_width=True)

    # If there are more charts than shown, provide a quick index
    if not show_all and pages > 1:
        page_select = st.selectbox('Go to page', list(range(1, pages+1)), index=st.session_state.chart_page)
        st.session_state.chart_page = page_select - 1

    # Key Insights (kept simple)
    st.markdown('### 🔍 Key Insights')
    insights = []
    if 'Accident Severity' in df.columns and len(df) > 0:
        insights.append(f"Most common severity: **{df['Accident Severity'].mode()[0]}**")
    if 'Weather Conditions' in df.columns and len(df) > 0:
        insights.append(f"Most frequent weather: **{df['Weather Conditions'].mode()[0]}**")
    if 'Number of Casualties' in df.columns:
        insights.append(f"Average casualties per accident: **{df['Number of Casualties'].mean():.1f}**")
    for insight in insights:
        st.markdown(f"- {insight}")

    # ===== Prediction analysis on uploaded dataset =====
    if 'model' in globals():
        try:
            st.markdown('---')
            st.markdown('### 🧮 Prediction Analysis')
            st.markdown('Run the saved model on the uploaded dataset to inspect predicted severity and compare with actual severity (if present).')

            # Try to predict on uploaded dataframe
            try:
                preds = model.predict(df)
                df['Predicted Severity'] = preds
            except Exception as e:
                # try some lightweight cleaning then retry
                df_clean = df.copy()
                # Replace common placeholders
                df_clean = df_clean.replace({'Nil/Unknown': pd.NA, '': pd.NA})
                for col in df_clean.columns:
                    if df_clean[col].dtype == 'object':
                        df_clean[col] = df_clean[col].fillna('Unknown').astype(str)
                    else:
                        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)
                preds = model.predict(df_clean)
                df['Predicted Severity'] = preds

            # Predicted severity distribution
            fig_pred = px.histogram(df, x='Predicted Severity', color='Predicted Severity', title='Predicted Severity Distribution')
            st.plotly_chart(fig_pred, use_container_width=True)

            # If actual labels exist, show comparison
            if 'Accident Severity' in df.columns:
                st.markdown('#### Actual vs Predicted')
                ct = pd.crosstab(df['Accident Severity'], df['Predicted Severity'], normalize='index') * 100
                # Heatmap-like table
                try:
                    fig_ct = px.imshow(ct.fillna(0), labels=dict(x='Predicted', y='Actual', color='Percentage'), x=ct.columns, y=ct.index, text_auto=True, title='Actual vs Predicted (% by actual class)')
                    st.plotly_chart(fig_ct, use_container_width=True)
                except Exception:
                    st.dataframe(ct)

                # Also show raw confusion counts for clarity
                cm = pd.crosstab(df['Accident Severity'], df['Predicted Severity'])
                st.markdown('Confusion matrix (counts):')
                st.dataframe(cm)

            # If predict_proba is available, display average probabilities by predicted class
            if hasattr(model, 'predict_proba'):
                try:
                    probs = model.predict_proba(df)
                    classes = list(model.classes_)
                    prob_df = pd.DataFrame(probs, columns=[f'Prob_{c}' for c in classes])
                    # attach predicted class
                    prob_df['Predicted Severity'] = df['Predicted Severity']
                    avg_probs = prob_df.groupby('Predicted Severity').mean().reset_index()
                    st.markdown('#### Average predicted probabilities by predicted class')
                    st.dataframe(avg_probs)
                except Exception:
                    st.info('Prediction probabilities unavailable for this dataset.')

            # Allow user to download the predictions
            if 'Predicted Severity' in df.columns:
                csv_preds = df.to_csv(index=False)
                st.download_button('Download predictions CSV', data=csv_preds, file_name='predictions.csv', mime='text/csv')

        except Exception as e:
            st.warning(f'Prediction analysis could not be completed: {e}')

    # Download summary (unchanged)
    st.markdown('### 💾 Download Analysis')
    if st.button('Generate Analysis Report'):
        summary = pd.DataFrame()
        for column in df.columns:
            if pd.api.types.is_numeric_dtype(df[column]):
                summary[column] = [df[column].mean(), df[column].median(), df[column].std(), df[column].min(), df[column].max()]
        summary.index = ['Mean','Median','Std Dev','Min','Max']
        csv = summary.to_csv()
        st.download_button(label='Download Summary Statistics', data=csv, file_name='accident_analysis_summary.csv', mime='text/csv')

    # Feedback and Model Enhancement panel (kept but moved after visualizations)
    st.markdown('---')
    st.markdown('### 🔄 Model Enhancement Analysis')
    if 'Accident Severity' in df.columns:
        st.markdown('#### 📊 Feature Correlation with Severity')
        # correlation chart already included above; show brief suggestions
        st.markdown('#### 🔍 Potential Missing Factors')
        st.markdown('''
        Consider collecting these additional factors to improve model accuracy:
        - Distance from nearest emergency services
        - Road maintenance history
        - Traffic density at time of accident
        - Driver experience (years)
        - Vehicle age and condition
        - Emergency response time
        - Road design features (width, shoulders, etc.)
        - Historical accident data for location
        ''')
        st.markdown('#### 📝 Help Improve the Model')
        feedback_type = st.selectbox('What aspect of the model needs improvement?', ['Prediction Accuracy','Feature Importance','User Interface','Risk Analysis','Other'])
        feedback_text = st.text_area('Please describe your suggestion or report any prediction inconsistencies:', height=100)
        report_prediction = st.checkbox('Report a specific prediction')
        if report_prediction:
            cols = st.columns(3)
            with cols[0]:
                actual_severity = st.selectbox('Actual Severity', ['Fatal','Serious','Minor'])
            with cols[1]:
                predicted_severity = st.selectbox('Predicted Severity', ['Fatal','Serious','Minor'])
            with cols[2]:
                confidence_level = st.slider('How confident are you?', 0, 100, 50)
        if st.button('Submit Feedback'):
            st.success('Thank you for your feedback! This will help improve the model.')
            feedback_data = {'type': feedback_type, 'text': feedback_text, 'timestamp': pd.Timestamp.now()}
            if report_prediction:
                feedback_data.update({'actual_severity': actual_severity, 'predicted_severity': predicted_severity, 'confidence': confidence_level})
            st.json(feedback_data)

st.markdown("---")
st.info("💡 Tip: Use this tool to analyze accident trends and identify key factors to improve road safety.")
