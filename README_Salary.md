# 💼 Salary Prediction using Linear Regression from Scratch

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![NumPy](https://img.shields.io/badge/NumPy-Only-green?logo=numpy)
![No Sklearn](https://img.shields.io/badge/Training-No%20Sklearn-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning project that predicts salary based on years of experience by implementing **Linear Regression completely from scratch** using only NumPy — no Scikit-learn for training. Achieved **~95%+ R² Score**.

> 🌟 **What makes this special:** The entire gradient descent optimization is hand-coded, demonstrating a deep understanding of how linear regression actually works under the hood.

---

## 📌 Problem Statement

Given a person's **years of experience**, predict their **salary**. While this is a classic regression problem, the goal here is not just to solve it — but to build the algorithm from the ground up, understanding every step of gradient descent.

---

## 📁 Project Structure

```
salary-prediction-linear-regression/
│
├── Salary_Prediction_Linear_Regression.ipynb   # Main Jupyter Notebook
├── Salary_Data.csv                             # Dataset (30 samples)
├── README.md                                   # Project documentation
└── requirements.txt                            # Python dependencies
```

---

## 📊 Dataset

- **Rows:** 30 samples
- **Columns:** 2 features

| Feature | Description |
|---------|-------------|
| YearsExperience | Years of professional experience (1.1 to 10.5) |
| **Salary** | **Target: Annual salary in USD ($37,731 – $122,391)** |

---

## 🧠 Algorithm — From Scratch

### Model:
$$\hat{y} = w \cdot x + b$$

### Loss Function (MSE):
$$L = \frac{1}{2n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### Gradient Descent Update Rules:
$$w \leftarrow w + \alpha \cdot \frac{1}{n} \sum (y_i - \hat{y}_i) \cdot x_i$$
$$b \leftarrow b + \alpha \cdot \frac{1}{n} \sum (y_i - \hat{y}_i)$$

### Key Features of the Implementation:
- ✅ **Random weight initialization**
- ✅ **Manual Z-score normalization** (no sklearn's StandardScaler)
- ✅ **Early stopping** — stops when loss change < 1e-6
- ✅ **Loss history tracking** for convergence visualization
- ✅ **Validated against Scikit-learn** — results are nearly identical

---

## 📈 Results

| Metric | Value |
|--------|-------|
| **R² Score** | ~0.95+ |
| **Convergence** | ~160 iterations (out of max 1000) |
| **RMSE** | ~$5,500 |
| **MAE** | ~$4,600 |

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/salary-prediction-linear-regression.git
cd salary-prediction-linear-regression
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook
```bash
jupyter notebook Salary_Prediction_Linear_Regression.ipynb
```

Or open in **Google Colab**:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Programming Language |
| NumPy | Core math & gradient descent |
| Pandas | Data loading & manipulation |
| Matplotlib & Seaborn | Visualization |
| Scikit-learn | Metrics evaluation & comparison only |

---

## 📦 Requirements

```
numpy>=1.21
pandas>=1.3
matplotlib>=3.4
seaborn>=0.11
scikit-learn>=1.0
jupyter>=1.0
```

---

## 🔮 Future Improvements

- [ ] Extend to **Multiple Linear Regression** (more features)
- [ ] Add **Polynomial Regression** for non-linear data
- [ ] Implement **Ridge / Lasso Regularization** from scratch
- [ ] Add **K-Fold Cross Validation**
- [ ] Build an interactive **Streamlit web app** for predictions

---

## 👤 Author

**Uday Kumar**  
📧 uday6384kumar@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/uday-kumar-4a7095380/) | [GitHub](https://github.com/udaykum-math)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

*⭐ If you found this project helpful, please give it a star!*
