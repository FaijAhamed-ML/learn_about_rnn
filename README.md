# 🔁 Learn About RNN

Hands-on notebooks from my journey into **sequence modeling**. I start with a basic Recurrent Neural Network (RNN), look at how it learns through Backpropagation Through Time (BPTT), and then move on to **LSTM** to see how it fixes the weaknesses of a vanilla RNN.

Every experiment uses the same task, **IMDB movie review sentiment classification**, and is implemented in both **TensorFlow/Keras** and **PyTorch**, so the frameworks and models can be compared fairly.

---

## 📂 Repository Structure

| Notebook | Framework | What it covers |
|---|---|---|
| `Introduction to Sequence Modeling and RNNs with tensorflow.ipynb` | TensorFlow / Keras | Intro to sequence data and a `SimpleRNN` sentiment classifier |
| `Introduction to Sequence Modeling and RNNs with pytorch.ipynb` | PyTorch | The same intro, with step-by-step comments explaining *why* each step is needed |
| `rnn_architectureAndBPTT_TENSORfLOW.IPYNB` | TensorFlow / Keras | RNN architecture and how BPTT works, with the model summary |
| `rnn_architectureAndBPTT_PYTORCH.IPYNB` | PyTorch | Custom `nn.Module` RNN, training loop and batched evaluation |
| `learn_LSTM.ipynb` | TensorFlow / Keras | RNN vs LSTM, trained and evaluated side by side |

---

## 🧠 What I Learned

- **Sequence modeling basics**: why text needs a model that keeps memory of earlier tokens
- **Text preprocessing**: limiting the vocabulary to the top 10,000 words and padding every review to 200 tokens
- **Embedding layers**: turning word indices into dense 128-dimensional vectors
- **RNN architecture**: the hidden state is passed from one time step to the next
- **BPTT**: how gradients flow back through time, and why they can vanish on long sequences
- **LSTM**: gated memory that handles long-range dependencies far better than a simple RNN
- **Framework comparison**: building the same model in Keras (`Sequential`) and in PyTorch (`nn.Module`, `DataLoader`, manual training loop)

---

## 🏗️ Model Setup

| Setting | Value |
|---|---|
| Dataset | IMDB reviews (25,000 train / 25,000 test) |
| Vocabulary size | 10,000 |
| Sequence length | 200 (post-padded) |
| Embedding dim | 128 |
| Hidden units | 128 |
| Output | 1 neuron, sigmoid (positive / negative) |
| Loss | Binary cross-entropy |
| Optimizer | Adam |
| Epochs / batch size | 5 / 32 |

**RNN:** `Embedding → SimpleRNN(128, tanh) → Dense(1, sigmoid)`
**LSTM:** `Embedding → LSTM(128) → Dense(1, sigmoid)`

---

## 📊 Results

Test accuracy after 5 epochs:

| Model | Framework | Test Accuracy |
|---|---|---|
| SimpleRNN | TensorFlow | ~58.8% |
| SimpleRNN (BPTT notebook) | TensorFlow | ~57.9% |
| SimpleRNN | PyTorch | ~54.4% – 58.0% |
| SimpleRNN (in LSTM notebook) | TensorFlow | ~58.3% |
| **LSTM** | **TensorFlow** | **~86.6%** |

### 🔍 Key takeaway
A simple RNN barely beats guessing on 200-token reviews, because its gradients vanish over long sequences. Swapping in an **LSTM** raises test accuracy from about **58% to about 87%** with no other changes. That is the clearest demonstration of why gated architectures exist.

Note that the LSTM's validation loss starts to rise in the last epochs, which points to overfitting. Dropout, early stopping, or a bidirectional layer would be sensible next steps.

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/FaijAhamed-ML/learn_about_rnn.git
cd learn_about_rnn

# Install dependencies
pip install tensorflow torch numpy jupyter

# Launch Jupyter
jupyter notebook
```

Open any notebook and run the cells from top to bottom. The IMDB dataset is downloaded automatically through `tensorflow.keras.datasets`.

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- PyTorch
- NumPy
- Jupyter Notebook

---

## 🔭 Next Steps

- GRU and Bidirectional LSTM
- Dropout and early stopping to reduce overfitting
- Pretrained embeddings (GloVe / Word2Vec)
- Attention mechanisms and Transformers

---

## 👤 Author

**Faij Ahamed**
AI/ML Engineering student • GitHub: [@FaijAhamed-ML](https://github.com/FaijAhamed-ML)

⭐ If you found this helpful, consider giving the repo a star!
