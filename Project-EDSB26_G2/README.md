# EDSB project: Telco Customer Churn

A churn study for a telecom company in California. In Q3 the company lost 28.4% of its
existing customers. The project finds which customers are most likely to leave
and which ones the retention team should contact first, when it can only contact
a small share of the base each month.

**Project scaffold:** Henrique Carreiro and João Azambuja, Enterprise Data Science
Bootcamp, NOVA IMS, 2026-27

**Group 2 (EDSB26_G2): **André Capote** - 20251637 | **João Gonçalves** - 20210781 | **Paulo Amaro** - 20251643 | **Tomás Ramos** - 20251625

## The questions

Questions:
- which customer characteristics are associated with churn?
- which customers have the highest churn risk?
- whom should we contact first?

## What is in this folder

.
|-- README.md                     this file: what the project is and how to run it
|-- requirements.txt              the packages the project asks for
|-- requirements-installed.txt    the packages really installed, with versions (pip freeze)
|-- .gitignore                    what Git must never track
|-- data
|   `-- raw                       the five Excel files as received. Never changed
|       |-- Telco_customer_churn_demographics.xlsx
|       |-- Telco_customer_churn_location.xlsx
|       |-- Telco_customer_churn_population.xlsx
|       |-- Telco_customer_churn_services.xlsx
|       `-- Telco_customer_churn_status.xlsx
|-- notebooks
|   `-- Project-EDSB26_G2.ipynb   the whole analysis, sections 0 to 6
|-- Presentation-EDSB26_G2.pdf    the final presentation (slides and appendices A to G)
|-- reports
|   `-- generated                 reports and charts made by the code. Ignored by Git
`-- Gradio                        the interactive dashboard (Hugging Face Space)
    |-- app.py                    the Gradio interface (five tabs)
    |-- model.py                  data loading, features and the winning model
    |-- README.md                 the Space card read by Hugging Face
    |-- requirements.txt          the packages the Space installs
    `

## If you received this as a zip

Unzip it, then open the folder in VS Code (File > Open Folder). Make sure
the dot files come along (on a Mac, press Cmd+Shift+. in Finder to see them).

## Set up

You need Python 3.13, Git and Visual Studio Code, as in the course installation
guide.


1. Build the environment from the package list. In VS Code: Ctrl+Shift+P,
   then Python: Create Environment, Venv, Python 3.13, and tick
   `requirements.txt`. In a terminal it is:

     ```
    py -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Mac and Linux)
    python -m pip install -r requirements.txt
    ```

2. Check that the five data files are in `data/` (see The data, below).

3. Save what was really installed, with exact versions:

   ```
   python -m pip freeze > requirements-installed.txt
   ```

If the environment ever breaks, delete the `.venv` folder and repeat step 1.
Nothing is lost: `.venv` holds none of your work.

## Run

Run all commands from the project folder, with the environment active.

Open `notebooks/Project-EDSB26_G2.ipynb` in VS Code, choose the `.venv` kernel
and run everything in order (**Restart**, then **Run All**).

The notebook reads the five Excel files from `../data/raw` (section 0.2), so no
path has to be changed on another computer. It writes its tables to
`reports/generated`:

| File | What it holds |
|---|---|
| `reports_experiments_churn.csv` | the metrics of every candidate model on train, validation and test |

| Section | What it does |
|---|---|
| 0 | Setup, data loading, merge and integrity checks, analytical population |
| 1 | Exploratory analysis: demographics, location, services, status, cross-dataset relationships (Problem 1) |
| 2 | Feature selection and feature engineering |
| 3 | Baseline model: logistic regression, priority list and coefficients |
| 4 | Model comparison on train / validation / test, winner chosen on validation, test opened once |
| 5 | Customer prioritization: top-k precision, recall and lift, ranking by expected value (Problem 3) |
| 6 | Conclusions: answers to Problems 1, 2 and 3 |

## The data

Telco Customer Churn (IBM), 7,043 customers in California, in
five tables. The files were given on the course Moodle page (Project Datasets,
TELCO_CHURN).

| File | What it holds | Key |
|---|---|---|
| `Telco_customer_churn_demographics.xlsx` | age, gender, marital status, dependents | Customer ID |
| `Telco_customer_churn_location.xlsx` | city, zip code, coordinates | Customer ID |
| `Telco_customer_churn_services.xlsx` | contract, tenure, services, offer, charges | Customer ID |
| `Telco_customer_churn_status.xlsx` | status, churn label, Churn Score, CLTV, churn reason | Customer ID |
| `Telco_customer_churn_population.xlsx` | population by zip code | Zip Code |

The four customer tables are joined one to one on `Customer ID`, and the
population table by `Zip Code`. Section 0.3 checks that no customer is lost or
duplicated in the merge.

The column to predict is `Customer Status`: **1 = Churned, 0 = Stayed**. The 454
customers with status *Joined* arrived during the quarter and had no time to
leave, so they are left out. The analysis uses the 6,589 existing customers, of
whom 28.4% churned.

## The model

Section 4 compares nine candidates (a baseline, logistic regression, a decision
tree, a random forest and gradient boosting, with and without new features) on a
60 / 20 / 20 split into train, validation and test. The winner is chosen on the
**validation PR-AUC**, because churners are the minority and the team cares about
the customers at the top of the list. The test set is opened only once, at the
end.

The winner is **gradient boosting with calibrated probabilities and feature
engineering**. On the test set (1,318 customers) it reaches a PR-AUC of 0.885
and a ROC AUC of 0.938.

The model uses only what is known about a customer before they leave: contract,
tenure, services, charges, offer, payment method and demographics. Columns that
come from the churn itself or from another model are left out on purpose:
`Churn Score`, `CLTV`, `Churn Category`, `Churn Reason`, `Satisfaction Score`,
`Total Revenue` and `Churn Label`. A model that uses them would look better but
could not be used on a customer whose outcome nobody knows yet.


## Reproducibility and limitations

- Every random step uses `random_state = 42`. Gradient boosting can still give
  slightly different probabilities on another computer or library version. The
  top 10% and the +28% do not change, but numbers such as the churners found in
  the top 20% can move by a few customers.
- One quarter of data: the results show associations, not causes, and the model
  has not been tested on a later quarter.
- Monthly revenue is historical (`Total Charges` / tenure) and stands in for
  future value. The analysis does not include profit margin, the cost of a
  retention action or how often it works.

## Dashboard

`Gradio` holds a Gradio app with the results, published as a Hugging Face
Space: https://huggingface.co/spaces/tomasramos2/gradio_project. 
It has five tabs:

| Tab | What it shows |
|---|---|
| Who leaves | churn rate by segment (contract, tenure, offer, ...) |
| Priority list | the test customers ranked by churn probability or by expected value, with the contact capacity chosen by the user |
| Customer simulator | the churn probability of one customer described by hand |
| Score a file | churn probabilities for a CSV of customers uploaded by the user |
| Model | the performance of the winning model |

`model.py` retrains the winning model from `telco_churn.csv` when the app
starts, with the same features and `random_state` as the notebook.


## Rules of this project

- `data/raw` is read-only. `reports/generated` is made by the notebook, so it can
  be deleted and rebuilt, and Git ignores it.
- The reports we write (the presentation and the AI usage log) are our work. They
  live in `reports` and are committed.
- `requirements.txt` says what we ask for. `requirements-installed.txt` says
  what we got. Both are committed.
- The notebook runs from top to bottom with no error and no path tied to one
  computer.

## Acknowledgments and references

The table shows what this project takes from elsewhere; the numbers refer to the
reference list below. Everything else was written by the group.

| Component | Source | Reference | License |
|---|---|---|---|
| Folder layout and README structure | EDSB class 3 scaffold, based on Cookiecutter Data Science | [1], [2] | Course material; MIT |
| Dataset, `data/raw/*.xlsx` | IBM Telco Customer Churn sample data | [3] | _check_ |
| Package list in `requirements.txt` | Course installation guide | [4] | Course material |

### References

1. H. Carreiro and J. Azambuja. Enterprise Data Science Bootcamp. Course Moodle page.
2. IBM. *Telco Customer Churn* (IBM Cognos Analytics sample data). Given on the course Moodle page.
3. NOVA IMS. *Enterprise Data Science Bootcamp, 2026-27: software installation guide*. Course Moodle page.

### Tools

The code uses pandas, NumPy, SciPy, scikit-learn, Matplotlib, seaborn, openpyxl,
Streamlit and Plotly (dashboard) and the Python standard library. They are listed
with their versions in `requirements-installed.txt`.
