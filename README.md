# 🚗 Indian Road Accident Severity Predictor

An advanced machine learning application that predicts and analyzes road accident severity based on various environmental, vehicular, and human factors.

## 🎯 Features

- **Real-time Severity Prediction**: Predict accident severity (Minor/Serious/Fatal) using machine learning
- **Risk Analysis**: Detailed analysis of risk factors and safety recommendations
- **Interactive Visualizations**: Comprehensive data visualization and pattern analysis
- **Feedback System**: Continuous model improvement through user feedback
- **Data Analysis**: Upload and analyze accident datasets

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)

### Installation

1. Clone the repository:
```bash
git clone [repository-url]
cd model03
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # For Linux/Mac
.\venv\Scripts\activate   # For Windows
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

### Running the Application

1. Start the Streamlit app:
```bash
python  python -m streamlit run app.py
```

2. Open your web browser and navigate to:
```
http://localhost:8501
```

## 📊 Usage

### Making Predictions

1. Fill in the accident details in the sidebar:
   - Location information
   - Time details
   - Road conditions
   - Weather conditions
   - Vehicle information
   - Driver details

2. Click "Predict Accident Severity" to get the prediction

### Analyzing Data

1. Upload your CSV dataset using the file uploader
2. Explore various visualizations:
   - Severity distribution
   - Weather impact analysis
   - Temporal patterns
   - Road condition effects
   - Casualty analysis

### Model Enhancement

- Provide feedback on predictions
- Report inconsistencies
- Suggest new features
- Help improve accuracy

## 🤖 Model Details

### Algorithm
- Random Forest Classifier
- Trained on historical accident data
- Regular retraining with validated feedback

### Features Used
- Weather conditions
- Road type and condition
- Time and date
- Vehicle information
- Driver details
- Location characteristics
- Traffic conditions

### Performance Metrics
- Accuracy optimization for fatal accidents
- Balanced precision across severity classes
- Regular validation against new data

## 📈 Data Analysis

The application provides comprehensive analysis including:
- Temporal trends
- Geographical patterns
- Risk factor correlation
- Severity distribution
- Casualty analysis
- Weather impact assessment

## 🔐 Privacy and Security

- No personal data storage
- Anonymous feedback collection
- Local prediction processing
- Secure data handling

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Team

- Data Scientists
- Traffic Safety Experts
- ML Engineers
- UI/UX Designers

## 📫 Support

For support and queries:
- Use the in-app feedback form
- Create an issue in the repository
- Contact the development team

## 🔄 Versioning

We use semantic versioning. Current version: 1.0.0 (October 2025)

## 📚 Documentation

Detailed documentation is available in the `docs` folder:
- API Reference
- Model Documentation
- Data Dictionary
- User Guide

## 🙏 Acknowledgments

- Traffic Safety Department
- Data Contributors
- Open Source Community
- Beta Testers
