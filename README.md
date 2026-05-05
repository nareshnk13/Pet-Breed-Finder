# 🐶 Pet Breed Finder - Classifier

Pet Breed Finder is an AI-powered web application that allows users to upload a photo of a dog and automatically identify its breed from 120 different possible categories. The app features a beautiful, responsive, and modern UI built with Streamlit and uses a deep learning model trained with TensorFlow/Keras.

## ✨ Features
- **Instant Breed Identification:** Upload an image of a dog and instantly get predictions for the most likely breeds.
- **Top-K Predictions:** The model returns the top 5 most probable breeds along with their confidence scores.
- **Modern User Interface:** A custom-styled "light theme" UI with glass-morphism cards, modern typography, and clean layouts.
- **CSV Export:** Easily export prediction results into a downloadable CSV file.
- **Robust Image Processing:** Automatically resizes and processes images to 224x224 pixels to match the input requirements of the MobileNetV2 architecture.

## 🛠️ Technology Stack
- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **Machine Learning:** [TensorFlow](https://www.tensorflow.org/) & Keras (MobileNetV2 Architecture)
- **Image Processing:** Pillow (PIL) & NumPy
- **Data Handling:** Pandas & JSON

## 📁 Project Structure
```
projectfolder/
│
├── main.py              # Main application entry point featuring the production-ready UI
├── app.py               # Alternative/development version of the application
├── index.py             # Alternative/development version of the application
├── best_model.keras     # Pre-trained MobileNetV2 TensorFlow model
├── classes.json         # JSON dictionary mapping model output indices to breed names
├── banner.jpg           # UI Banner image (fallback alias: 0f6802dd-9ab0-4f0d-937b-3bdc8276bd4c.png)
└── README.md            # Project documentation
```

## 🚀 How to Run Locally

### Prerequisites
Make sure you have Python installed on your machine. You will need the following libraries:
- `streamlit`
- `tensorflow`
- `numpy`
- `Pillow`
- `matplotlib`

You can install them via pip:
```bash
pip install streamlit tensorflow numpy Pillow matplotlib pandas
```

### Running the App
1. Open your terminal or command prompt.
2. Navigate to the project directory:
   ```bash
   cd path/to/projectfolder
   ```
3. Run the Streamlit application:
   ```bash
   python -m streamlit run main.py
   ```
4. The application should automatically open in your default web browser at `http://localhost:8501`.

## 🧠 Model Details
The underlying model uses **MobileNetV2**, which provides a great balance between accuracy and computational efficiency, making it highly suitable for real-time inference in web applications.

⚠️ Note:
The trained model file (best_model.keras) is not included due to size limits.
You can:
1. Train the model using provided code
2. Or download from Google Drive (link below)
3. https://drive.google.com/file/d/1SMiGrlcMztnDsIrx6DHVRUa7FXibTYdp/view?usp=drive_link

## 📝 License & Usage
Feel free to modify and expand upon this codebase for educational and personal projects.
