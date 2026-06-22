#  AI Music Generation using LSTM

##  Project Overview

This project is an AI-based Music Generation System developed using Python, TensorFlow, and LSTM (Long Short-Term Memory) Neural Networks.

The model learns musical patterns from MIDI files and generates new music sequences automatically. The generated notes are converted into a playable MIDI file.

---

##  Features

* Read MIDI music files
* Extract musical notes using music21
* Convert notes into numerical sequences
* Train an LSTM deep learning model
* Generate new music notes
* Create playable MIDI output files

---

## 🛠 Technologies Used

* Python
* TensorFlow / Keras
* Music21
* NumPy
* LSTM Neural Networks

---

##  Project Structure

```plaintext
Music_Generation_AI
│
├── dataset/
├── generated_music.mid
├── main.py
├── music_model.keras
├── requirements.txt
└── README.md
```

---

##  Workflow

```plaintext
MIDI Files
    ↓
Extract Notes
    ↓
Convert Notes to Sequences
    ↓
Train LSTM Model
    ↓
Generate New Notes
    ↓
Create MIDI File
```

---

##  How to Run

### 1. Open Project in VS Code

Open the project folder in Visual Studio Code.

### 2. Install Dependencies

```bash
pip install tensorflow music21 numpy
```

or

```bash
pip install -r requirements.txt
```

### 3. Add MIDI Files

Place your `.mid` files inside the `dataset` folder.

Example:

```plaintext
dataset/
├── Fur Elise.mid
├── moonlight-sonata.mid
├── Beethoven Piano.mid
```

### 4. Run the Program

```bash
python main.py
```

### 5. Output

The project generates:

```plaintext
music_model.keras
generated_music.mid
```

---

## Learning Outcomes

Through this project I learned:

* Deep Learning fundamentals
* Sequence Prediction
* LSTM Neural Networks
* MIDI Data Processing
* AI-based Music Generation
* TensorFlow Model Training

---

##  Future Improvements

* Support chords and harmony
* Train on larger datasets
* Generate multi-instrument music
* Use Transformer-based models
* Improve rhythm generation

---

##  Author

Bhuvana Sai

CodeAlpha AI Internship Project

