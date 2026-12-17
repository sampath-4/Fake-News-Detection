# Fake News Detection Using NLP and Machine Learning

## 1. Project Overview

This project focuses on detecting fake and real news articles using Natural Language Processing (NLP) and Machine Learning.

The system analyzes news headlines and article content, processes the text, converts it into numerical features using TF-IDF, and classifies articles using different machine learning algorithms.

Three classification algorithms are implemented and compared:

- Logistic Regression
- Multinomial Naive Bayes
- Passive Aggressive Classifier (SGDClassifier)

## 2. Project Objectives

- Load and understand a labelled news dataset.
- Clean and preprocess news articles.
- Handle missing values and duplicate records.
- Perform exploratory data analysis.
- Convert text into numerical features using TF-IDF.
- Train multiple machine learning classifiers.
- Evaluate and compare model performance.
- Visualize classification results.
- Save the trained model and TF-IDF vectorizer.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Regular Expressions (RE)
- Joblib
- Jupyter Notebook

## 4. Dataset

**Dataset file:** `news_articles.csv.zip`

The dataset contains 2,096 news articles with information such as:

- Author
- Publication date
- News title
- Article text
- Language
- Website URL
- Article type
- News label (Fake or Real)
- Image information

**Target variable:** `label`

The labels are encoded as:

- Real = 0
- Fake = 1

### Data Cleaning Summary

| Processing stage | Remaining records |
|---|---:|
| Original dataset | 2,096 |
| After removing missing labels and text | 2,050 |
| After removing duplicates | 2,040 |
| After filtering English articles | 1,962 |
| After removing short-text outliers | 1,914 |

### Final Class Distribution

- Fake news: 1,174 articles
- Real news: 740 articles

## 5. Project Workflow

### Step 1: Environment Setup

Imported the required Python libraries and performed a basic sanity test to verify that the machine learning environment was working.

### Step 2: Data Loading and Inspection

- Loaded the compressed CSV dataset.
- Examined the dataset structure.
- Checked missing values.
- Inspected article labels and data types.

### Step 3: Data Cleaning and Preparation

Performed the following operations:

- Removed records with missing labels or article text.
- Removed exact duplicate records.
- Filtered the dataset to English-language articles.
- Converted publication dates into datetime format.
- Handled missing image information.
- Removed articles containing fewer than 10 words.

### Step 4: Data Leakage Investigation

Investigated the relationship between article type and news labels.

The analysis showed that article type was deterministically associated with the target label in this dataset.

Therefore, `type` and `site_url` were excluded from the model inputs.

The model uses news titles and article text instead.

### Step 5: Text Preprocessing

Created a text-cleaning function to:

- Convert text to lowercase.
- Remove URLs.
- Remove HTML tags.
- Remove punctuation and special characters.
- Remove English stop words.
- Remove words containing fewer than three characters.

Combined the article title and article text into a single content field.

### Step 6: TF-IDF Vectorization

Used `TfidfVectorizer` to convert textual information into numerical features.

Configuration:

- Maximum features: 5,000
- N-gram range: (1, 2)
- Minimum document frequency: 2

The dataset was split into training and testing sets using an 80:20 ratio before fitting the vectorizer.

### Step 7: Machine Learning Model Training

Trained and compared three classification algorithms:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Passive Aggressive Classifier

### Step 8: Model Evaluation

Evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Five-fold Cross-Validation F1-score

### Step 9: Visualization

Generated the following visualizations:

- Class distribution chart
- Article subtype breakdown chart
- Confusion matrix
- Model performance comparison chart

## 6. Model Performance

The following results were obtained from the current notebook execution:

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7493 | 0.7527 | 0.8809 | 0.8118 |
| Logistic Regression | 0.7598 | 0.8235 | 0.7745 | 0.7982 |
| Passive Aggressive | 0.7441 | 0.7940 | 0.7872 | 0.7906 |

**Best model by test F1-score:** Multinomial Naive Bayes.

### Best Model Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Real | 0.74 | 0.54 | 0.62 |
| Fake | 0.75 | 0.88 | 0.81 |

Overall test accuracy: **74.93%**

These are results from the current notebook, not independently validated final performance figures.

**Evaluation limitation:** TF-IDF was fitted before cross-validation, and model selection used test F1-score. This can introduce evaluation bias. A revised pipeline should fit TF-IDF separately within each cross-validation fold and select the model using validation results before evaluating once on the untouched test set.

## 7. Project Structure

```text
Fake-News-Detection/
│
├── fake_news_detection.ipynb
│
├── news_articles.csv.zip
│
├── outputs/
│   ├── class_distribution.png
│   ├── article_type_breakdown.png
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   ├── tfidf_vectorizer.joblib
│   └── best_fake_news_model.joblib
│
├── requirements.txt
│
└── README.md
```

## 8. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### Step 3: Open the Notebook

Open `fake_news_detection.ipynb` using Jupyter Notebook or PyCharm.

### Step 4: Add the Dataset

Place `news_articles.csv.zip` in the project directory, or update the dataset path in the notebook.

### Step 5: Execute the Notebook

Run all cells sequentially to perform data preprocessing, model training, evaluation, and visualization.

## 9. Key Learnings

Through this project, I gained practical experience in:

- Natural Language Processing.
- Text preprocessing using Python.
- Regular expressions.
- Handling missing values and duplicates.
- Exploratory Data Analysis.
- TF-IDF vectorization.
- Logistic Regression.
- Multinomial Naive Bayes.
- Passive Aggressive Classification.
- Model evaluation and comparison.
- Data leakage awareness.
- Saving machine learning models using Joblib.

## 10. Limitations

- Model performance depends on the quality and representativeness of the training dataset.
- The classifier learns patterns from labelled examples; it does not independently fact-check claims.
- New topics, writing styles, and sources may affect prediction accuracy.
- The current evaluation procedure needs improvement to avoid selection bias.

## 11. Conclusion

This project demonstrates the application of Natural Language Processing and Machine Learning to news classification.

By combining text preprocessing, TF-IDF vectorization, and multiple classification algorithms, the project explores how machine learning can identify patterns associated with fake and real news articles.

It provided practical experience with the machine learning workflow, from dataset preparation to model training, evaluation, visualization, and model saving.

## Author

Your Name

Data Analytics and Machine Learning Internship — Project 2