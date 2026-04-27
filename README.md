# Acne Type Classification System

A comprehensive medical-tech web application for detecting and classifying various types of acne using state-of-the-art Deep Learning models (YOLOv5 and CNNs).

## 🚀 Features

### User Capabilities
- **Real-time Detection**: Live camera feed analysis to detect acne types (Blackheads, Whiteheads, Pustules, etc.) with bounding boxes.
- **Image Upload Prediction**: Upload high-quality images for detailed classification and analysis.
- **Acne Type Insights**: Detailed information about detected acne, including descriptions, recommended cures, and severity levels.
- **Prediction History**: Track past scans and results through a personalized history dashboard.
- **Modern UI/UX**: Premium, responsive interface designed for medical-tech applications.

### Administrative Management
- **User Monitoring**: View and manage all registered users.
- **Account Controls**: Edit user details or manage account status.
- **System Dashboard**: Overview of system activity and user registrations.

## 🛠️ Technology Stack
- **Backend**: Django (Python)
- **Object Detection**: YOLOv5 (PyTorch)
- **Image Classification**: VGG16/CNN (TensorFlow/Keras)
- **Data Analysis**: Scikit-learn, Pandas, NumPy
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript, FontAwesome
- **Database**: SQLite (Default)

## 📋 Prerequisites
- Python 3.12.2 or higher
- Webcam (for live detection)

## 🔧 Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt --no-deps
   ```
2. **Database Setup**:
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

3. **Run the application**:
   ```bash
   python manage.py runserver
   ```

4. **Access the application**:
   Open your browser and navigate to `http://127.0.0.1:8000`.
