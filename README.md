CNN-based Radiological Abnormalities Detection System 🩺
An advanced full-stack application designed to automatically detect radiological abnormalities in medical imaging (such as X-rays) using Convolutional Neural Networks (CNN) and YOLOv8.

🚀 Features
Medical Image Upload: Securely upload radiological images using a clean, responsive interface.
AI-Powered Detection: Leverages Python-based YOLOv8 and CNN models to predict and highlight abnormalities.
Detailed PDF Reports: Generate and download comprehensive diagnostic reports directly from the browser (powered by jspdf and html2canvas).
Full-Stack Architecture: Modern React frontend coupled with an Express/Node.js backend, communicating with Python ML scripts.
🛠️ Technologies Used
Frontend
React (Create React App) - User Interface
html2canvas & jsPDF - For generating downloadable medical reports
Axios / Fetch - API communication
Backend
Node.js & Express - REST API server
Multer - Handling image uploads
Python Integration - Execution of ML scripts via child processes
Machine Learning
YOLOv8 - Object detection model for localizing abnormalities
TensorFlow/Keras - (Optional/Supported based on predict.py logic) CNN for image classification
Python 3 - Model execution (predict.py, yolov8.py)
📂 Project Structure
text

radiology/
├── frontend/                  # React application
│   ├── public/
│   ├── src/
│   └── package.json           
├── backend/                   # Node.js + Express API server
│   ├── controllers/           # API request handlers
│   ├── Routes/                # Express route definitions
│   ├── models/                # ML model weights and configs
│   ├── uploads/               # Temporary image storage
│   ├── predict.py             # Python script for CNN predictions
│   ├── yolov8.py              # Python script for YOLOv8 inference
│   ├── server.js              # Entry point for the backend
│   └── package.json
└── README.md                  # Project documentation
💻 Getting Started
Prerequisites
Node.js (v16 or higher recommended)
Python 3.8+
Required Python libraries (e.g., ultralytics for YOLOv8, tensorflow/torch, opencv-python)
Backend Setup
Navigate to the backend directory:
bash

cd backend
Install Node dependencies:
bash

npm install
Install Python dependencies: (Ensure you have your virtual environment activated if you use one)
bash

pip install ultralytics opencv-python pillow # Add other dependencies required by predict.py
Start the backend development server:
bash

npm start
The server will typically start on port 5000 or as defined in your .env file.
Frontend Setup
Open a new terminal and navigate to the frontend directory:
bash

cd frontend
Install dependencies:
bash

npm install
Start the React development server:
bash

npm start
Open your browser and navigate to http://localhost:3000.
🤝 Contributing
Contributions are welcome! If you'd like to improve the models, UI, or backend logic, please fork the repository and submit a pull request.

📝 License
This project is intended for research and educational purposes. Always consult a qualified radiologist or medical professional for real-world medical diagnosis.
