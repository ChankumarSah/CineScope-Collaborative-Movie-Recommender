# 🎬 CineScope — Collaborative Movie Recommender | Python

📊 AI-Powered Collaborative Filtering System for Personalized Movie Recommendations  
📌 End-to-End Project: Data Processing → User-Item Matrix → Similarity Modeling → Recommendation Engine  
⭐ Highlight: Built collaborative filtering models using cosine, euclidean, and manhattan similarity to recommend movies based on user behavior  

---

## 🚀 Project Overview

This project implements a **collaborative filtering-based movie recommendation system** that suggests movies based on **user similarity and viewing patterns**.

📊 Dataset includes user-movie interactions and ratings  

👉 The goal is to:
- Recommend movies based on similar users  
- Capture user preferences and behavior  
- Improve personalization using collaborative filtering  

---

## 🎯 Business Use Case

Streaming platforms need to:

- Provide personalized recommendations  
- Increase user engagement and watch time  
- Retain users through relevant content  

👉 Key Question:  
**How can we recommend movies based on user behavior and preferences?**

---

## 🧠 How It Works

1. Load and preprocess user-movie interaction data  
2. Create a **user-item matrix**  
3. Compute similarity between users using:
   - Cosine similarity  
   - Euclidean distance  
   - Manhattan distance  
4. Identify similar users  
5. Recommend movies based on similar user preferences  

---

## 🛠 Tech Stack

### ✔ Programming
- Python  

### ✔ Libraries
- Pandas  
- NumPy  
- Scikit-learn  
- Pickle  

---

## 📂 Project Structure
```
CineScope-Collaborative-Movie-Recommender
│
├── collab_movie.py
├── df_raw_collab.pkl
├── user_movie_df.pkl
├── title_movie_df.pkl
├── vectors_collab.pkl
├── model_cosine.pkl
├── model_euclidean.pkl
├── model_manhattan.pkl
├── movieid_to_imdb.pkl
├── requirements.txt
└── README.md
```
---

---

## 📊 Models Used

- Cosine Similarity Model  
- Euclidean Distance Model  
- Manhattan Distance Model  

👉 Enables comparison of different similarity approaches  

---

## 📈 Features

- User-based collaborative filtering  
- Multiple similarity models  
- Personalized movie recommendations  
- Efficient similarity computation  
- Scalable architecture  

---

## 📊 Key Highlights

- Built recommendation engine using user similarity  
- Compared multiple distance metrics for performance  
- Efficient handling of sparse user-item data  
- Demonstrates real-world recommendation system design  

---

## 🎯 Impact

- Improved personalization using collaborative filtering  
- Enabled user-based recommendation strategy  
- Demonstrated practical application of ML in recommender systems  
- Built scalable recommendation logic for real-world use  

---

## ⭐ Future Enhancements

- Hybrid recommendation system (content + collaborative)  
- Real-time recommendation engine  
- Deployment using Streamlit / Flask  
- Integration with live movie APIs  

---

## 👨‍💻 Author

**Chandan Kumar Sah**  
Data Analyst | SQL • Power BI • Python • Machine Learning  

---

⭐ If you found this project useful, consider giving it a **star**
