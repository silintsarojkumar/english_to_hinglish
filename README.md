# 🇮🇳 English to Hinglish Translator using Fine-Tuned Transformers

An end-to-end Natural Language Processing (NLP) project that translates English sentences into Hinglish (Hindi written in the Roman alphabet) using a fine-tuned Transformer-based Sequence-to-Sequence model.

The project covers the complete ML workflow, including dataset preparation, model fine-tuning, evaluation, model saving, and deployment through a FastAPI backend with a web-based interface.

## 🚀 Project Overview

The objective is to build a custom English-to-Hinglish translation model that understands English sentences and generates natural Hinglish translations.

Instead of relying on external translation APIs, this project uses a locally fine-tuned Transformer model for inference.

## ✨ Key Features

- **Custom Transformer Fine-Tuning:** Fine-tuned a pretrained Seq2Seq model for English-to-Hinglish translation.
- **Large-Scale Dataset:** Trained using the English-to-Hinglish dataset containing approximately 184K translation pairs.
- **Text Translation:** Converts English sentences into Hinglish.
- **Local Model Inference:** Runs the trained model locally without requiring an external LLM API.
- **FastAPI Backend:** Provides a REST API for translation.
- **Web Interface:** Offers a simple interface for interacting with the translation model.
- **GPU/CPU Support:** Automatically detects CUDA availability and selects the appropriate device.
- **Optimized Generation:** Uses beam search for generating translations.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Model Architecture | Transformer Encoder-Decoder (Seq2Seq) |
| Tokenization | Hugging Face Tokenizer |
| Dataset | English-to-Hinglish |
| Backend | FastAPI |
| API Server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Model Format | Safetensors |

## 📊 Dataset

**Dataset:** [English to Hinglish – FindNItAI](https://huggingface.co/datasets/findnitai/english-to-hinglish)

Dataset contains approximately 184,000 English-Hinglish sentence pairs.

Dataset split:

| Split | Samples |
|---|---:|
| Training | 128,987 |
| Validation | 16,123 |
| Testing | 16,124 |

## 🧠 Model Training

The model was fine-tuned using Hugging Face Transformers and PyTorch.

### Training Configuration

| Parameter | Value |
|---|---|
| Learning Rate | 3e-4 |
| Batch Size | 8 |
| Gradient Accumulation Steps | 2 |
| Epochs | 3 |
| Maximum Input Length | 128 |
| Optimizer | AdamW |
| Training Framework | PyTorch |

### Training Progress

The validation loss improved throughout training.

| Epoch | Validation Loss |
|---|---:|
| 1 | 0.5068 |
| 2 | 0.4450 |
| 3 | 0.4265 |

The final fine-tuned model was saved locally and integrated into the FastAPI application.

## 🏗️ Project Architecture

```text
              English Input
                    |
                    v
              Web Interface
                    |
                    v
                FastAPI
                    |
                    v
             Input Processing
                    |
                    v
              Tokenizer
                    |
                    v
         Fine-Tuned Transformer
                    |
                    v
             Text Generation
                    |
                    v
             Hinglish Output
                    |
                    v
              Web Interface
```

## 📂 Project Structure

```text
english_to_hinglish/
│
├── Artificts/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer files
│   └── model configuration
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── transformer_finetuning_for_hinglish.ipynb
│
├── main.py
├── req.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/silintsarojkumar/english_to_hinglish.git

cd english_to_hinglish
```

### 2. Create Virtual Environment

```bash
py -3.12 -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r req.txt
```

### 4. Run the FastAPI Application

```bash
python -m uvicorn main:app --reload
```

The backend will start at:

```text
http://127.0.0.1:8000
```

### 5. Access the Web Interface

Open:

```text
http://127.0.0.1:8000/ui/
```

### 6. API Documentation

FastAPI automatically provides interactive API documentation.

```text
http://127.0.0.1:8000/docs
```

## 🔌 API Endpoints

### 1. Health Check

**GET** `/health`

Checks whether the application and model are running.

### 2. Translate Text

**POST** `/translate`

Request:

```json
{
  "text": "How are you doing today?"
}
```

Example response:

```json
{
  "input": "How are you doing today?",
  "translation": "Aaj tum kaise ho?"
}
```

### 3. Home

**GET** `/`

Returns the application status and selected inference device.

## 🔍 Example Translation

| English Input | Hinglish Output |
|---|---|
| How are you? | Aap kaise ho? |
| What are you doing? | Tum kya kar rahe ho? |
| I am learning machine learning. | Main machine learning seekh raha hoon. |

*Examples are illustrative; actual model outputs may vary.*

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Transformer-based NLP architectures.
- Sequence-to-Sequence model fine-tuning.
- Dataset preprocessing and splitting.
- Model training and validation.
- PyTorch-based model development.
- Hugging Face Transformers.
- Model serialization and loading.
- REST API development using FastAPI.
- Deploying ML models for real-world inference.

## 🔮 Future Improvements

- Add BLEU and other translation evaluation metrics.
- Improve translation quality through further fine-tuning.
- Support Hindi-to-English translation.
- Add multilingual translation capabilities.
- Optimize model inference and response latency.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**Saroj Kumar**

B.Tech – Computer Science & Engineering (AI & ML)

- GitHub: [@silintsarojkumar](https://github.com/silintsarojkumar)
- LinkedIn: [Saroj Kumar](https://www.linkedin.com/in/sarojkumariitm/)
- Portfolio: [sarojkumar.vercel.app](https://sarojkumar.vercel.app/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with Python, PyTorch, Hugging Face Transformers, and FastAPI.**
