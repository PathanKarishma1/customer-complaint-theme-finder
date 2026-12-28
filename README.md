# Customer Complaint Theme Finder (ML/NLP)

A Streamlit application that discovers recurring themes in customer complaint narratives using **Natural Language Processing (NLP), TF-IDF, and K-Means clustering**.

**Dataset:** The original `complaints_processed.csv` dataset is not included in this repository because of its file size and data-sharing considerations. Obtain the dataset separately and place it inside the `data/` folder before running the application.

## Features

- Load the dataset from `data/complaints_processed.csv` or upload another CSV file.
- Dataset preview, missing-value and duplicate checks.
- Product distribution and complaint-length histogram.
- TF-IDF vectorization using unigrams and bigrams.
- K-Means clustering with adjustable number of clusters (K) and feature count.
- Elbow method and cosine silhouette score diagnostics for K=2–8.
- Display top keywords and representative complaints for each cluster.
- Compare discovered clusters with the existing `product` column (not used for model training).
- Download clustered complaint results as a CSV file.

## Project Structure

```text
customer_complaint_theme_finder/
│
├── app.py
├── README.md
├── requirements.txt
├── run_windows.bat
│
├── data/
│   └── complaints_processed.csv
│
├── src/
│   ├── __init__.py
│   └── analysis.py
│
├── tests/
│   └── test_analysis.py
│
└── results/
    ├── cluster_results_1.png.jpeg
    ├── cluster_results_2.png.jpeg
    ├── cluster_results_3.png.jpeg
    ├── cluster_results_4.png.jpeg
    └── silhouette_score.png.jpeg
```

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- K-Means Clustering
- Pytest

## Run in VS Code (Windows PowerShell)

### 1. Clone the repository

```powershell
git clone https://github.com/PathanKarishma1/customer-complaint-theme-finder.git
```

### 2. Open the project folder

```powershell
cd customer-complaint-theme-finder
```

### 3. Create a virtual environment

```powershell
py -m venv .venv
```

### 4. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Add the dataset

Place the separately obtained `complaints_processed.csv` file inside the `data/` folder.

The expected location is:

```text
data/complaints_processed.csv
```

### 7. Run the application

```powershell
streamlit run app.py
```

Streamlit opens at:

`http://localhost:8501`

### If PowerShell blocks virtual environment activation

Use these commands instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Recommended First Run

- **Complaint text column:** `narrative`
- **Complaints to cluster:** 20,000 (default)
- **Number of clusters (K):** 6
- **Maximum TF-IDF features:** 15,000

The original dataset contains 162,421 rows. To keep execution time and memory usage manageable, the application defaults to clustering a reproducible sample of up to 20,000 complaints.

The K comparison is calculated using a sample of up to 5,000 complaints for faster execution.

## Project Workflow

1. **Exploratory Data Analysis (EDA):** Examine dataset dimensions, missing narratives, duplicate records, product categories, and complaint lengths.
2. **Text Cleaning:** Remove blank and duplicate complaint narratives and normalize text.
3. **TF-IDF Vectorization:** Convert complaint narratives into numerical features using English stop-word removal and unigrams/bigrams.
4. **Choosing K:** Compare inertia using the elbow method and cosine silhouette scores for K values from 2 to 8.
5. **K-Means Clustering:** Group similar complaints without using predefined target labels.
6. **Cluster Interpretation:** Identify themes using top keywords and representative complaint examples.
7. **Export Results:** Download the clustered complaint dataset as a CSV file.

## Testing

The project includes automated unit tests using Pytest.

Run the tests with:

```powershell
python -m pytest -v
```

**Test results:** All 3 automated tests passed.

- Text column detection.
- Removal of empty and duplicate complaint narratives.
- Text normalization.

## Final Experiment Results

### Configuration

| Parameter | Value |
|---|---|
| Dataset | complaints_processed.csv |
| Complaints clustered | 20,000 |
| Algorithm | K-Means |
| Vectorization | TF-IDF |
| Number of clusters | 8 |
| Maximum TF-IDF features | 15,000 |

### Discovered Complaint Themes

| Cluster | Discovered Theme | Complaints |
|---|---|---:|
| 0 | Credit Report Errors | 5,156 |
| 1 | Loan and Mortgage Problems | 3,926 |
| 2 | Identity Theft | 1,034 |
| 3 | Debt Collection Disputes | 2,707 |
| 4 | Unauthorized Credit Inquiries | 690 |
| 5 | Late Payment Reporting | 1,400 |
| 6 | Credit Card Problems | 2,395 |
| 7 | Bank Account and Transaction Problems | 2,692 |
| **Total** | | **20,000** |

### Model Evaluation

| Evaluation | Silhouette Score |
|---|---:|
| Before preprocessing | 0.0119 |
| After preprocessing | 0.0143 |
| Improvement | +0.0024 |

The silhouette score improved slightly after removing common boilerplate phrases. However, the overall score remains low, indicating that some complaint clusters overlap.

The results show that K-Means can organize complaints into interpretable groups, but the discovered themes should be reviewed using keywords and representative complaint examples.

## Interview Points

- **Why did you choose this project?** To understand how NLP and machine learning can organize large volumes of customer feedback and discover recurring problems.
- **What problem does it solve?** It helps identify common themes in customer complaints without manually reading every complaint.
- **Why TF-IDF?** TF-IDF converts text into numerical features based on word importance.
- **Why K-Means?** K-Means groups similar complaint narratives into clusters without requiring predefined labels.
- **What is unsupervised learning?** It is a machine learning approach that finds patterns in data without predefined target labels.
- **How did you evaluate the model?** I used the elbow method and cosine silhouette scores, along with cluster sizes, keywords, and representative complaints.
- **What challenges did you face?** Cleaning text data, selecting the number of clusters, handling overlapping complaint themes, and interpreting cluster results.

## Troubleshooting

- **Dataset not found:** Ensure `data/complaints_processed.csv` exists.
- **Slow execution:** Reduce the clustering sample to 5,000–10,000 complaints and TF-IDF features to 5,000.
- **No useful keywords:** Check that `narrative` is selected and consider lowering `min_df` from 3 to 2 in `src/analysis.py`.
- **PowerShell activation blocked:** Use the direct `.venv\Scripts\python.exe` commands above.

## Author

**Karishma Pathan Khan**

GitHub: https://github.com/PathanKarishma1

**Project Repository:**  
https://github.com/PathanKarishma1/customer-complaint-theme-finder