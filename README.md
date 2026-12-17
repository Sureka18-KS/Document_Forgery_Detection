AI-Based Document Forgery Detection Website

Project Overview

The AI-Based Document Forgery Detection Website is a web application that helps identify whether a document image is authentic or forged using Artificial Intelligence and Machine Learning techniques.

Users can upload a document image through the website. The system analyzes the uploaded image and predicts whether it is genuine or forged.

Objectives

- To detect forged documents using AI and Machine Learning.
- To identify image manipulation and alterations.
- To provide a simple and user-friendly website.
- To improve document verification.

Technologies Used

- Python
- Flask
- Machine Learning
- OpenCV
- HTML
- CSS
- YOLOv8

Project Structure

Document_Forgery_Detection/
│
├── app.py
├── features.py
├── train_model.py
├── requirements.txt
├── dataset.csv
├── yolov8n.pt
├── dataset/
└── model/

Working Process

1. User opens the website.
2. User uploads a document image.
3. The system extracts image features.
4. AI/ML techniques analyze the document.
5. The website displays the prediction result.

Installation

Install the required libraries:

pip install -r requirements.txt

Run the Project

python app.py

Open the local website in your browser using the URL displayed in the terminal.

Expected Output

The website predicts whether the uploaded document is:

- Authentic
- Forged
- 
## Live Demo

[Click here to use Document Forgery Detection](https://document-forgery-detection-hs81.onrender.com)


Conclusion

This project provides an AI-based approach to document forgery detection. It helps users identify potentially manipulated documents through an easy-to-use web application.
