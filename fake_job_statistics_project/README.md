# A Bayesian Approach to Fake Job Posting Detection: A Statistical Analysis of Fraudulent and Legitimate Job Advertisements

A full-stack university **Statistics and Probability** project investigating Online Recruitment Fraud (ORF) using Descriptive Statistics, Contingency Analysis, Conditional Probability, and Bayes' Theorem on the original Kaggle Employment Scam Aegean Dataset (`fake_job_postings.csv`).

---

## 1. Project Overview

Rather than treating fake job detection as a black-box machine learning classifier, this application calculates and explains the exact probabilistic mechanics behind structural fraud indicators across **17,880 real job postings** (**17,014 legitimate** vs. **866 fraudulent**).

### Key Features
- **FastAPI Statistical Engine:** Loads `data/fake_job_postings.csv` dynamically and computes every statistic, contingency table, Chi-square test, and Bayesian posterior directly from dataset frequencies (zero hardcoded findings).
- **React + Recharts Dashboard:** Modern 8-page analytics interface with interactive Bayes' Theorem calculator, searchable/sortable dataset explorer, descriptive statistics, conditional probability tables, and visual analytics.
- **Reproducible Jupyter Notebook:** Fully executed academic notebook (`notebooks/Fake_Job_Statistical_Analysis.ipynb`) with mathematical derivations, verification assertions, and embedded plots.
- **Conference-Style Research Paper:** Two-column Word document (`research_paper/research_paper.docx`) reporting authentic dataset results, tables, 300-DPI figures, and verified academic references.

---

## 2. Dataset Source

- **Dataset:** Real or Fake: Fake Job Posting Prediction (EMSCAD)
- **Kaggle URL:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Location:** `data/fake_job_postings.csv` (17,880 rows × 18 columns)
- **Target Variable (`fraudulent`):** `0` = Legitimate (95.16%), `1` = Fraudulent (4.84%)

---

## 3. Core Statistical Concepts Used

1. **Descriptive Statistics:** Arithmetic mean, median, mode, sample variance ($s^2$), sample standard deviation ($s$), missing-value audit, and categorical frequency distributions.
2. **Conditional Probability:** Two-way contingency tables computing $P(F \mid X) = \frac{P(F \cap X)}{P(X)} = \frac{\text{Count}(F \cap X)}{\text{Count}(X)}$ alongside Pearson $\chi^2$ independence tests.
3. **Bayes' Theorem:**
   $$P(F \mid X) = \frac{P(X \mid F) \cdot P(F)}{P(X)}$$
   Cross-verified against direct conditional probability within a $10^{-12}$ tolerance.

---

## 4. Key Empirical Findings

- **Baseline Prior:** $P(F) = 866 / 17{,}880 = 4.8434\%$ (imbalance ratio **19.65 : 1**)
- **Strongest Single-Feature Signals:**
  - **No Company Profile:** $P(F \mid \text{No Profile}) = 17.74\%$ ($3.66\times$ prior)
  - **No Company Logo:** $P(F \mid \text{No Logo}) = 15.93\%$ ($3.29\times$ prior)
  - **Part-time Employment:** $P(F \mid \text{Part-time}) = 9.28\%$ ($1.92\times$ prior)
  - **Telecommuting = Yes:** $P(F \mid \text{Telecommuting}) = 8.34\%$ ($1.72\times$ prior)
  - **Salary Range Present:** $P(F \mid \text{Has Salary}) = 7.78\%$ ($1.61\times$ prior)
  - **No Screening Questions:** $P(F \mid \text{No Questions}) = 6.78\%$ ($1.40\times$ prior)

---

## 5. Project Structure

```text
fake_job_statistics_project/
├── backend/
│   ├── main.py              # FastAPI REST API endpoints & startup validation
│   ├── data_loader.py       # CSV ingestion, schema check & clean feature prep
│   ├── analysis.py          # Descriptive stats, missingness & conditional probabilities
│   ├── bayesian.py          # Bayes' Theorem engine & direct verification
│   ├── visualization.py     # 300-DPI Matplotlib/Seaborn charts & chart JSON APIs
│   ├── test_backend.py      # Automated pytest verification suite
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js       # Dev proxy (/api -> http://127.0.0.1:8000)
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       ├── charts/          # Recharts interactive graphs
│       ├── components/      # Reusable KPI cards, ContingencyTable, Loading/Error
│       ├── pages/           # 8 full-stack dashboard pages
│       ├── services/        # REST API client
│       └── styles/          # Navy/teal/white theme CSS
├── data/
│   └── fake_job_postings.csv
├── notebooks/
│   └── Fake_Job_Statistical_Analysis.ipynb
├── research_paper/
│   └── research_paper.docx
├── outputs/
│   ├── graphs/              # 5 generated 300-DPI PNG visualizations
│   └── statistical_reports/ # JSON statistical summary report
├── .gitignore
└── README.md
```

---

## 6. Installation & Startup Instructions

### Prerequisites Verified
- **Python 3.12+** (with virtual environment `.venv` in `fake_job_statistics_project/.venv`)
- **Node.js LTS (v26+)** & **npm**

### Step 1: Backend Setup (Python + FastAPI)
```powershell
cd fake_job_statistics_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

Start the FastAPI backend:
```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

### Step 2: Frontend Setup (React + Vite)
Open a second terminal:
```powershell
cd fake_job_statistics_project\frontend
npm.cmd install
npm.cmd run dev
```
- Open Dashboard in browser: `http://localhost:5173`

### Step 3: Run Jupyter Notebook
```powershell
cd fake_job_statistics_project
.\.venv\Scripts\python.exe -m jupyter notebook notebooks\Fake_Job_Statistical_Analysis.ipynb
```

### Step 4: Run Automated Verification Tests
```powershell
cd fake_job_statistics_project
.\.venv\Scripts\python.exe -m pytest backend\test_backend.py -v
```

---

## 7. API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend & dataset validation status |
| `GET` | `/api/dataset/overview` | Total rows, columns, duplicates & class split |
| `GET` | `/api/dataset/columns` | Schema, dtypes, missing counts & sample values |
| `GET` | `/api/dataset/preview` | Searchable, filterable, sortable paginated preview |
| `GET` | `/api/statistics/descriptive` | Mean, median, mode, variance, SD & categorical counts |
| `GET` | `/api/statistics/missing-values` | Column missingness overall and by class |
| `GET` | `/api/probability/conditional` | Contingency tables & $P(F \mid X)$ for all features |
| `GET` | `/api/bayesian/features` | Available Bayesian features and observed states |
| `GET` | `/api/bayesian/summary` | Ranked Bayesian posteriors & worked examples |
| `POST` | `/api/bayesian/calculate` | Dynamic Bayes' Theorem calculation & verification |
| `GET` | `/api/visualizations/distribution` | Class, missingness & prevalence chart data |
| `GET` | `/api/visualizations/conditional` | Conditional probability comparison chart data |
| `GET` | `/api/visualizations/bayesian` | Ranked Bayesian posterior chart data |

---

## 8. Limitations & Academic Integrity

- **Statistical Association ≠ Causation:** Elevated posterior probabilities indicate historical statistical association in EMSCAD, not causal proof.
- **Single-Feature Conditioning:** Bayes' Theorem calculations evaluate one observed characteristic at a time; joint multi-feature probabilities require conditional independence or joint tables.
- **Class Imbalance:** Because legitimate postings outnumber fraudulent postings 19.65:1, single-feature posteriors remain probabilistic risk indicators rather than deterministic predictions.
- **Author Placeholders:** `research_paper/research_paper.docx` and the dashboard About page use placeholders (`Student Name`, `University Name`, `Department`, `Course Name`) ready to customize prior to submission.
