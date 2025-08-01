# 👥 Face Attendance System

[![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-WebUI-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-VectorDB-1793D1?logo=faiss)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌟 Overview

**Face Attendance System** is a modern, easy-to-use platform for face recognition-based attendance, designed for both classroom and school-wide use. It scales naturally from small groups to thousands of users, and uses efficient indexing and deep learning to make checking attendance fast, secure, and student-friendly.

**Main Features:**
- 🚀 Dynamic switch between Flat Indexing and IVF according to dataset size.
- 💡 CRUD operations: Add, Delete, Rebuild, and Search faces with just a few clicks.
- 🤖 State-of-the-art face embedding with InceptionResnetV1 (vggface2).
- 🖼️ Live face detection and visualization.
- 👦 Adjustable confidence levels and similarity threshold for result filtering.
- 🏆 Interactive, beautiful reporting and statistics.

---

## 📦 Project Structure

```
face_attendance_system/
├── src/
│ ├── data_preparation.py # Data management & face detection
│ ├── indexing.py # Vector indexing (Flat IP/IVF)
│ └── query.py # Search, CRUD, logic coordinator
├── data/
│ ├── raw_images/ # Raw face images
│ ├── embeddings/ # Embedding/label files (.npy)
│ └── index/ # Vector index files (FAISS)
├── app.py # Main Streamlit web app
├── requirements.txt
└── README.md # This file!
```

---

## ⚙️ Installation

### 1. 🐍 Environment

Best to use a fresh Python 3.8/3.9 environment.

```
git clone https://github.com/traitimmuadoq/face-recognition.git
cd face_attendance_system
python -m venv venv
source venv/bin/activate # On Mac/Linux
venv\Scripts\activate # On Windows
pip install -r requirements.txt
```

### 2. 🏁 Start the Web App

```
streamlit run app.py
```

Once running, go to [http://localhost:8501](http://localhost:8501) and enjoy!

---

## 🚦 Quick Start

### Step 1: 📤 Upload Your Dataset

- Go to **Upload Dataset** tab.
- Upload several face images (JPG/PNG, 1 face per image is best).
- Click **Build Dataset** — wait for vectorization, indexing, and system setup.

### Step 2: 🔍 Search Face (Attendance)

- Go to **Search Face** tab.
- Upload a photo you want to check.
- Click **Search** to see top matching faces, similarity metrics, and face crops.

### Step 3: 👤 Manage People

- **Add**: Add more faces by uploading and naming them. See auto-detected face preview before confirming.
- **Delete**: Select a person and delete (includes image and embedding).
- **Rename**: Change existing names anytime.
- **View All**: See gallery of all enrolled faces.

### Step 4: 📊 Statistics

- See summary statistics: number of people, images, current vector index type, confidence settings, and people gallery.

---

## 🔍 How it Works

- **Face detection**: Uses MTCNN for robust, angle-invariant detection. Cropped faces are shown in the UI.
- **Embedding**: Uses InceptionResnetV1 (pretrained on vggface2) for powerful face features.
- **Vector Database**:
    - If n ≤ *threshold* ➡️ uses FlatIP (linear: high accuracy, fastest for small sets).
    - If n > *threshold* ➡️ uses IVF (inverted file index: fast for large sets).
    - The *threshold* is user-adjustable in the Sidebar and takes effect instantly!
- **Similarity**: Cosine similarity via Inner Product.
- **Confidence**: Classification into 🟢 High, 🟡 Medium, 🔴 Low confidence, using similarity % cutoffs. Threshold slider controls what matches are considered "valid".

---

### Data Preparation (Face Detection & Embedding)

---

### Streamlit App (app.py)

- **Four main tabs:** Upload Dataset, Search, Manage People, Statistics.
- **Live face detection UI:** For both search and manage operations.
- **Threshold sliders and controls:** Tune similarity and IVF threshold on-the-fly.
- **Admin tools:** Rename, delete, and detailed display with images.

---

## 📝 Confidence Levels

| Confidence | Similarity % | Meaning                  | Action                    |
|------------|-------------|--------------------------|---------------------------|
| 🟢 High    | ≥85%        | Nearly certain, correct  | Auto-approve              |
| 🟡 Medium  | 75-84%      | Likely correct           | Recommend to double-check |
| 🔴 Low     | <75%        | Possibly incorrect       | Require manual validation |

---

## 💡 Why This System?

- **For students:** Intuitive code structure, clear logic, hands-on modern ML and DB.
- **For production:** Handles growing datasets, enables real-time CRUD, and is easy to maintain.
- **For everyone:** 100% free and open source, extensible to any attendance or verification scenario.

---

## 🛠️ Tech Stack

- **Programming:** Python 3.8+
- **ML:** facenet-pytorch (for face detection & recognition)
- **Vector DB:** faiss-cpu (for fast similarity search)
- **UI:** Streamlit (for beautiful, interactive dashboard)

---

## 🤝 Credits

- Deepface base research: [Google](https://arxiv.org/abs/1704.08666)
- PyTorch and FAISS open source communities.
- All users who contributed ideas and bug reports! 🚀

---
