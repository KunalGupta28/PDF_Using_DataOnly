# Learning Probability Density Function Using GAN (Data-Only Approach)

## 📌 Title

Learning an Unknown Probability Density Function Using Generative Adversarial Network (GAN)

---

## 📂 Dataset

* **Dataset:** India Air Quality Data (Dataset link: https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data)
* **Feature Used:** NO₂ (Nitrogen Dioxide) concentration
* **Source:** Kaggle
* Only the **NO₂ column** is used as the base variable (x)

### Preprocessing Performed

* Missing values removed
* Converted to float
* Standardized using mean–std normalization
* Used only samples of transformed variable for learning

---

## 🎯 Objective

The objective of this project is to **learn the probability density function of a transformed variable using only data samples**, without assuming any parametric distribution.

A **Generative Adversarial Network (GAN)** is used to implicitly learn the distribution, and **Kernel Density Estimation (KDE)** is applied on generator samples to estimate the PDF.

No analytical PDF form is used at any stage.

---

## ⚙️ Methodology

### Step 1 — Feature Selection

* Extract NO₂ concentration values → treated as variable **x**

---

### Step 2 — Data Transformation

Each value is transformed using the assignment transformation rule:

[
z = x + a_r \cdot \sin(b_r x)
]

Where parameters are computed from roll number:

* a_r = 0.5 × (roll mod 7)
* b_r = 0.3 × ((roll mod 5) + 1)
* r = roll mod 10

This creates a **non-linear transformed variable z** with an unknown distribution.

---

### Step 3 — GAN-Based Distribution Learning

A Generative Adversarial Network is trained using only samples of **z**.

#### Generator Network

* Input: Random noise ~ N(0,1)
* Architecture:

  * Linear(1 → 32)
  * ReLU
  * Linear(32 → 32)
  * ReLU
  * Linear(32 → 1)
* Output: Synthetic z samples

#### Discriminator Network

* Input: Real or generated z samples
* Architecture:

  * Linear(1 → 32)
  * LeakyReLU
  * Linear(32 → 32)
  * LeakyReLU
  * Linear(32 → 1)
  * Sigmoid
* Output: Probability of being real

---

### Training Strategy

* Batch size = 128
* Optimizer = Adam
* Loss = Binary Cross Entropy
* Label smoothing applied to real labels
* Small Gaussian noise added to real samples for stability
* Generator noise input ~ Normal(0,1)
* Training done for multiple epochs until loss stabilizes

The GAN learns the distribution **only from samples of z** — no parametric assumption is used.

---

## 📈 PDF Estimation from Generator

After GAN training:

1. Generate large number of synthetic samples from Generator
2. Apply **Kernel Density Estimation (KDE)**
3. Estimate PDF from generated samples
4. Compare with histogram of real z

Bandwidth is selected adaptively using generator sample standard deviation.

---

## 📊 Outputs Generated

* Training loss curves (Generator vs Discriminator)
* Histogram of real transformed samples
* Histogram of GAN-generated samples
* KDE-based estimated PDF
* Mode coverage statistics
* Mean/std comparison
* Quantile comparison

---

## 🔍 Observations

### Mode Coverage

The generator captures the major modes and spread of the transformed data distribution. Histogram overlap shows good alignment.

---

### Training Stability

Loss curves show expected GAN oscillations but remain bounded and stable. No collapse observed.

---

### Distribution Quality

The KDE-based PDF from generator samples closely follows the histogram of real transformed data, indicating successful implicit density learning.

---

## ✅ Assignment Requirements Satisfied

* ✔ Transformation applied using roll-based parameters
* ✔ Only transformed samples used for learning
* ✔ No parametric PDF assumed
* ✔ GAN used to learn distribution
* ✔ Generator used to produce samples
* ✔ KDE used for PDF estimation
* ✔ Mode coverage and stability analyzed

---

## 🧠 Key Learning

This project demonstrates that **GANs can learn complex probability distributions directly from data samples**, even when the true analytical PDF is unknown.

It highlights how adversarial learning can be used for **density modeling without explicit formulas**.

---

## 🛠 Tech Stack

* Python
* PyTorch
* NumPy / Pandas
* Scikit-learn KDE
* Matplotlib

---

## 📌 Author

Assignment-2 — https://github.com/KunalGupta28/PDF_Using_DataOnly.git
