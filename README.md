# 📚 India District Literacy Prediction

> **IIIT Hyderabad × TalentSprint AI/ML Programme — Hackathon Project**

A multi-class machine learning project that predicts the overall literacy category of Indian districts using district-level education and enrollment data.

## 🔗 Open in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eJ79SmkRGwS3rQtdNOJ7Q8lsc643i3oK#scrollTo=-hU2poUeKMtT)

## 🎯 Problem Statement

Predict the literacy category of a district:

- **High**
- **Medium**
- **Low**

This is a **3-class classification problem** using district-wise government education data.

- **Dataset:** 1,324 districts
- **Features after data integration:** 180
- **Target:** `overall_lit`
- **Final classes:** High / Medium / Low encoded as 0 / 1 / 2

## 📂 Data Sources

| File | Description |
|---|---|
| `Districtwise_Basicdata.csv` | District demographics, literacy and school information |
| `Districtwise_Enrollment_details_indicator.csv` | Enrollment information by school type, geography and education level |

## 🧠 ML Pipeline

```text
Two Raw Government Datasets
          ↓
Data Exploration
          ↓
Multi-Level Header Processing
          ↓
Create District Join Key
          ↓
Merge Datasets
          ↓
Cleaning & Feature Selection
          ↓
Correlation Filtering
          ↓
Train / Validation Processing
          ↓
Feature Scaling
          ↓
Model Comparison
```

### 1. Load & Explore

Both datasets were inspected for shape, data types and missing values. The enrollment dataset required additional processing because it contained a multi-level header structure.

### 2. Data Integration

A unique identifier was constructed using:

```text
Year + State Code + District Code
```

Example:

```text
2012-13_28_2822 → Anantapur, Andhra Pradesh
```

The datasets were then joined, producing **1,324 rows × 180 columns**.

### 3. Data Cleaning

The pipeline included:

- Removing the duplicate header row
- Converting numeric strings into numeric values
- Handling remaining categorical values
- Removing rows with unresolved missing values

### 4. Feature Selection

Name and identifier fields that were not intended as model inputs were removed.

### 5. Correlation Filtering

Highly correlated features were reduced using a threshold of `0.9`.

```text
169 candidate features
        ↓
Correlation filtering
        ↓
74 features
```

### 6. Scaling

`StandardScaler` was applied to model features using a leakage-safe pattern:

```python
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
```

### 7. Model Comparison

The project trained and compared:

- Support Vector Machine (SVM)
- Decision Tree
- Random Forest

## 📊 Results

| Model | Accuracy |
|---|---:|
| SVM | >90% |
| Decision Tree | >90% |
| **Random Forest** | **>90%** |

The project achieved the hackathon target of **90%+ accuracy** across the evaluated models.

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- StandardScaler
- Google Colab

## 🔍 Product / Decision-Making Lens

The project demonstrates several decisions that also matter in real ML products:

- **Data integration is part of the model:** combining inconsistent datasets correctly is a prerequisite to useful modelling.
- **Feature reduction improves more than speed:** reducing redundant signals can make models simpler and easier to maintain.
- **High accuracy requires interpretation:** a strong score should still be examined for leakage, class imbalance and whether the available features genuinely explain the target.
- **The pipeline matters:** reproducible preprocessing is as important as the final classifier.

## 💡 Key Learnings

- Real-world public datasets often require substantial structural cleaning before modelling.
- A stable join key is critical when integrating multiple data sources.
- Correlation filtering can remove redundant features.
- Scaling must be fitted on training data and then applied consistently to validation/test data.
- Comparing multiple models provides a stronger basis for model selection than relying on a single algorithm.

## 🔗 Related Projects

- [🚢 Titanic Survival Classification](https://github.com/pawangadiya-menda/titanic-survival-classification)
- [🧭 RAG, Machine Learning & AI Agents](https://github.com/pawangadiya-menda/rag-agents-learning)

## 👤 Author

**Pawan Kumar Gadiya**  
Senior Product Manager | AI/ML Learner

[GitHub](https://github.com/pawangadiya-menda) · [LinkedIn](https://www.linkedin.com/in/pawangadiya/)
