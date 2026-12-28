# Customer Complaint Theme Finder (ML/NLP)

A Streamlit application that discovers recurring themes in customer complaint narratives using **TF-IDF + K-Means**. The ZIP includes the uploaded `complaints_processed.csv` dataset.

## Features
- Bundled Kaggle CSV loaded automatically; optionally upload another CSV.
- Dataset preview, missing/duplicate checks, product distribution, and complaint-length histogram.
- TF-IDF using unigrams and bigrams.
- K-Means clustering with adjustable K and feature count.
- Elbow/inertia and cosine silhouette diagnostics for K=2–8 on a sample of up to 5,000 complaints.
- Top terms and representative complaints for each cluster.
- Optional comparison against the existing `product` column after clustering (not used to train clusters).
- Download clustered complaints as CSV.

## Run in VS Code (Windows PowerShell)

1. Extract the ZIP and open the `customer_complaint_theme_finder` folder in VS Code.
2. Open **Terminal → New Terminal**.
3. Run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit opens at `http://localhost:8501`.

## Recommended first run
- Complaint text column: `narrative`
- Complaints to cluster: `20,000` (default; reproducible sample)
- K: `6`
- Maximum TF-IDF features: `15,000`

The full source CSV has 162,421 rows. The app defaults to at most 20,000 complaints for clustering to keep runtime and memory usage reasonable on a typical laptop. Increase the sample only if your machine handles it comfortably. The K comparison is calculated on up to 5,000 rows for speed.

## Workflow
1. **EDA:** inspect dataset shape, missing narratives, duplicates, product categories, and text lengths.
2. **Cleaning:** remove blank and duplicate complaint narratives. Source text is already substantially preprocessed, so only light normalization is applied.
3. **TF-IDF:** convert narratives into sparse numerical features with English stop-word removal and unigrams/bigrams.
4. **Choose K:** compare inertia (elbow method) and sampled cosine silhouette scores for K=2–8.
5. **K-Means:** group complaints without using the product label.
6. **Interpretation:** review top terms and representative complaints, then decide what each cluster appears to represent.
7. **Export:** download the clustered data as a CSV.

## Interview points
- This is **unsupervised learning**: K-Means discovers groups without being given target labels.
- TF-IDF represents how informative a word/phrase is within a document relative to the corpus.
- The elbow and silhouette metrics are diagnostics, not automatic proof that one K is best. Inspect cluster sizes, keywords, and examples too.
- The `product` column is only used after clustering for a descriptive comparison, not as a model input.
- Complaint themes can overlap; a cluster should be interpreted by reading representative examples.

## Troubleshooting
- **Dataset not found:** make sure `data/complaints_processed.csv` exists.
- **Slow or memory-heavy:** reduce the clustering sample to 5,000–10,000 and features to 5,000.
- **No useful terms:** check that `narrative` is selected and lower `min_df` from 3 to 2 in `src/analysis.py`.
- **PowerShell activation blocked:** use the direct `.venv\Scripts\python.exe` commands above.
## Final Experiment Results

### Configuration
- Dataset: `complaints_processed.csv`
- Complaints clustered: 20,000
- Algorithm: K-Means
- Vectorization: TF-IDF
- Number of clusters: 8
- Maximum TF-IDF features: 15,000

### Discovered Complaint Themes

| Cluster | Discovered theme | Complaints |
|---|---|---:|
| 0 | Credit Report Errors | 5,156 |
| 1 | Loan and Mortgage Problems | 3,926 |
| 2 | Identity Theft | 1,034 |
| 3 | Debt Collection Disputes | 2,707 |
| 4 | Unauthorized Credit Inquiries | 690 |
| 5 | Late Payment Reporting | 1,400 |
| 6 | Credit Card Problems | 2,395 |
| 7 | Bank Account and Transaction Problems | 2,692 |

### Model Evaluation

- Silhouette score before preprocessing: 0.0119
- Silhouette score after preprocessing: 0.0143
- Improvement: 0.0024

The score improved slightly after removing common boilerplate phrases. However, the low silhouette score indicates that some complaint clusters still overlap.

### Conclusion

The project demonstrates how Natural Language Processing and unsupervised machine learning can identify recurring themes in customer complaints. TF-IDF converts complaint narratives into numerical features, and K-Means groups similar complaints. The discovered clusters help organize large volumes of customer feedback and identify common problem areas.