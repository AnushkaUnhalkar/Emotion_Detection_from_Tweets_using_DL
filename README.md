# Emotion Detection from Tweets using Deep Learning

**Student Name:** Anushka Rajendra Unhalkar  
**Project Title:** Multi-Label Emotion Detection from Tweets using LSTM with Attention  
**Technology:** Python, TensorFlow, Streamlit, NLP  

---

## 📌 Project Overview
This project focuses on detecting **multiple emotions** from tweet text using **Deep Learning**.  
Unlike traditional single-label classification, this system supports **multi-label emotion detection**, where a single sentence can express more than one emotion.

Example:
> "I am happy but nervous" → joy + fear

---

## 🎯 Objectives
- Detect emotions such as **anger, fear, joy, love, sadness, surprise**
- Use **LSTM with Attention mechanism**
- Evaluate performance using **F1-score**
- Deploy an interactive **Streamlit web app**

---

## 📂 Project Structure
Emotion_Detection_Project/
│
├── app.py # Streamlit web app
├── clean_and_balance_dataset.py
├── requirements.txt
├── README.md
│
├── data/
│ └── emotion_multilabel.csv
│
├── saved_model/
│ ├── multilabel_lstm.h5
│ └── tokenizer.pkl
│
└── src/
├── preprocess_multilabel.py
├── train_multilabel.py
├── lstm_multilabel_attention.py
└── evaluate.py


---

## 🧠 Model Architecture
- **Embedding Layer**
- **LSTM (128 units)**
- **Attention Mechanism**
- **Global Average Pooling**
- **Dropout (0.5)**
- **Sigmoid Output Layer (Multi-Label)**

Loss Function: `binary_crossentropy`

---

## 📊 Evaluation Metrics
- Macro F1-Score
- Micro F1-Score
- Per-class Confusion Matrix

---

## 🌐 Web Application
The Streamlit app allows users to:
- Enter custom text
- Detect multiple emotions
- View confidence scores for each emotion

Run the app:
```bash
streamlit run app.py

✅ Key Features
✔ Multi-label emotion detection
✔ Attention-based explainability
✔ Clean & balanced dataset
✔ Streamlit demo
✔ GitHub-ready project

🚀 Future Enhancements
BERT-based emotion detection

Emoji-aware sentiment analysis

Real-time Twitter API integration

Emotion trend analysis

📜 License
This project is for academic and educational purposes.
