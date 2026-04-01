import pickle
import pandas as pd

MODEL_PATH = 'model_pipeline.pkl'
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

cols = [
    'State Name', 'City Name', 'Year', 'Month', 'Day of Week', 'Time of Day',
    'Number of Vehicles Involved', 'Number of Casualties', 'Number of Fatalities',
    'Weather Conditions', 'Road Type', 'Road Condition', 'Lighting Conditions',
    'Traffic Control Presence', 'Speed Limit (km/h)', 'Driver Age', 'Driver Gender',
    'Driver License Status', 'Alcohol Involvement', 'Accident Location Details', 'Vehicle Type Involved'
]

# Build a few test rows
rows = []
# 1: low risk, 0 fatalities
rows.append({
    'State Name':'Karnataka','City Name':'Bangalore','Year':2022,'Month':'January','Day of Week':'Monday','Time of Day':'Daylight',
    'Number of Vehicles Involved':1,'Number of Casualties':0,'Number of Fatalities':0,
    'Weather Conditions':'Clear','Road Type':'Urban Road','Road Condition':'Dry','Lighting Conditions':'Daylight',
    'Traffic Control Presence':'Signals','Speed Limit (km/h)':50,'Driver Age':30,'Driver Gender':'Male','Driver License Status':'Valid',
    'Alcohol Involvement':'No','Accident Location Details':'Straight Road','Vehicle Type Involved':'Car'
})
# 2: adverse conditions, no fatalities
rows.append({
    'State Name':'Uttar Pradesh','City Name':'Lucknow','Year':2023,'Month':'August','Day of Week':'Friday','Time of Day':'Dusk',
    'Number of Vehicles Involved':2,'Number of Casualties':3,'Number of Fatalities':0,
    'Weather Conditions':'Rainy','Road Type':'State Highway','Road Condition':'Wet','Lighting Conditions':'Dusk',
    'Traffic Control Presence':'None','Speed Limit (km/h)':90,'Driver Age':45,'Driver Gender':'Male','Driver License Status':'Valid',
    'Alcohol Involvement':'Yes','Accident Location Details':'Curve','Vehicle Type Involved':'Truck'
})
# 3: user-reported fatalities = 2 (should be used for override if >=1 behavior)
rows.append({
    'State Name':'Maharashtra','City Name':'Mumbai','Year':2024,'Month':'May','Day of Week':'Sunday','Time of Day':'Night',
    'Number of Vehicles Involved':3,'Number of Casualties':5,'Number of Fatalities':2,
    'Weather Conditions':'Clear','Road Type':'National Highway','Road Condition':'Dry','Lighting Conditions':'Dark',
    'Traffic Control Presence':'None','Speed Limit (km/h)':100,'Driver Age':50,'Driver Gender':'Male','Driver License Status':'Valid',
    'Alcohol Involvement':'Yes','Accident Location Details':'Bridge','Vehicle Type Involved':'Bus'
})
# 4: user-reported fatalities = 4 (should force Fatal)
rows.append({
    'State Name':'Maharashtra','City Name':'Mumbai','Year':2024,'Month':'May','Day of Week':'Sunday','Time of Day':'Night',
    'Number of Vehicles Involved':3,'Number of Casualties':6,'Number of Fatalities':4,
    'Weather Conditions':'Clear','Road Type':'National Highway','Road Condition':'Dry','Lighting Conditions':'Dark',
    'Traffic Control Presence':'None','Speed Limit (km/h)':100,'Driver Age':50,'Driver Gender':'Male','Driver License Status':'Valid',
    'Alcohol Involvement':'Yes','Accident Location Details':'Bridge','Vehicle Type Involved':'Bus'
})

df = pd.DataFrame(rows, columns=cols)

print('Test rows:')
print(df)

try:
    preds = model.predict(df)
    print('\nPredictions:')
    for i, p in enumerate(preds):
        print(f'Row {i+1}: {p}')
except Exception as e:
    print('Prediction failed:', e)

# Also show predicted probabilities if available
try:
    probs = model.predict_proba(df)
    print('\nPrediction probabilities:')
    for i, prob in enumerate(probs):
        print(f'Row {i+1}:', prob)
except Exception as e:
    print('Probability not available or failed:', e)
