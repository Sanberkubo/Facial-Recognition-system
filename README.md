*Facial Recognition System*

This project is a basic facial recognition setup that uses Python, OpenCV, and Haarcascade classifiers. The main purpose is to detect faces (and optionally eyes) from images or webcam input and run a recognition model on them. The project also includes a small HTML page for displaying results or running a simple interface.


*What the Project Does*

- Detects faces (and eyes if needed) using Haarcascade classifiers

- Runs a recognition model on the detected face

- Can be tested either through Python scripts or through a basic HTML interface

- Useful as a starting point for anyone trying to understand how OpenCV-based facial recognition works.


Facial-Recognition-system/
│
├── demo_files/            # Extra files used for demo.py
├── dta_files/             # Dataset or related files
├── haarcascade_eye_files/ # Haarcascade classifiers
├── main_files/            # Assets used by main.py or main.html
├── util_files/            # Utility-related files
│
├── demo.py                # Script for testing the system
├── haarcascade_eye.xml    # Eye detection classifier
├── main.html              # Simple frontend page
├── main.py                # Main recognition script
├── model.py               # Model loading or training script
└── utils.py               # Helper functions
