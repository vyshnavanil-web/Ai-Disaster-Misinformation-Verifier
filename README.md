# AI Disaster Misinformation Verifier

This is an Artificial Intelligence–based system that detects fake or misleading news during disasters like floods or earthquakes, especially on social media. 

It uses **Natural Language Processing (NLP)** to analyze the text of posts and **Computer Vision (CV)** to check whether any attached images are genuine or reused from old events.

The system gives a result showing whether the post is **Real, Fake, or Misleading**, along with a confidence percentage.

## Main Goal
The main goal of this project is to **reduce fake news and misinformation during disasters using AI and Python**.

## Features
- **NLP Module**: Analyzes the text of posts and emergency reports.
- **CV Module**: Checks attached images/videos for genuine evidence or faked patterns.
- **Forensic Scan**: Error Level Analysis (ELA) to identify digital manipulation.
- **Verification Dashboard**: Results with confidence percentages and audit logging.

## Installation
1. Activate your virtual environment:
   ```powershell
   venv\scripts\activate
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Running the Application
To launch the dashboard, run:
```powershell
streamlit run app.py
```

## Project Structure
- **/data**: Contains `tweets.csv`, `Disaster_Dataset`, and video samples.
- **/models**: Stores trained ML/CNN models (`.pkl`, `.keras`).
- **/scripts**: Training and data maintenance scripts.
- **/utils**: Utility functions (e.g., video processing).
- **/logs**: Historical verification reports.
- `app.py`: Main interactive dashboard.
- `requirements.txt`: Project dependencies.

## Technical Implementation
- **Text**: TF-IDF + Multinomial Naive Bayes.
- **Visuals**: Convolutional Neural Network (CNN) built with TensorFlow/Keras.
- **Interface**: Built with Streamlit for a premium user experience.
