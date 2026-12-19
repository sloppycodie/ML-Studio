# ML Studio

ML Studio is an interactive, Streamlit-based workspace for exploring
tabular datasets, performing exploratory data analysis (EDA), applying
common preprocessing techniques, building preprocessing transformations,
and experimenting with regression models.

The project is built with Python and Scikit-learn. It is intended as a
practical learning project for understanding the machine learning
workflow from raw CSV data to model evaluation.

## Features

### Dashboard

- Provides an overview of the ML Studio workspace.
- Shows whether a dataset has been uploaded.

### Data Explorer

- Upload and inspect CSV datasets.
- View dataset dimensions and duplicate-row count.
- Preview the first rows, last rows, or a random sample.
- Inspect column information, missing values, numerical statistics,
  and categorical statistics.
- Review empty columns, duplicate columns, and numerical/categorical
  column lists.
- Inspect an individual column's data type, missing values, unique
  values, and total values.
- Download a dataset analysis report as CSV.

### Exploratory Data Analysis (EDA)

- View numerical feature distributions with interactive histograms.
- Inspect potential outliers with boxplots.
- Explore correlations between numerical features.
- Visualize relationships between pairs of numerical features with
  scatterplots.

### Preprocessing Lab

Apply common data-cleaning and feature-transformation operations to the
working dataset:

- Missing-value imputation, with configurable numerical and
  categorical strategies.
- One-hot encoding.
- Ordinal encoding with a user-defined category order.
- Standard scaling.
- Min-max scaling.
- Duplicate-row removal, with configurable duplicate retention.
- Power transformation using Yeo-Johnson or Box-Cox.
- Function transformations: `log1p`, square root, square, and
  reciprocal.
- Numerical binning using uniform or quantile strategies.

The original uploaded dataset is retained separately from the working
dataset. You can reset the working dataset to the original data and
download the processed dataset as CSV.

### Pipeline Builder

- Select numerical columns for scaling with `StandardScaler` or
  `MinMaxScaler`.
- Select categorical columns for one-hot encoding.
- Choose whether unselected columns should be dropped or passed
  through.
- Fit the selected transformations and preview the resulting dataset.
- Download the transformed dataset as CSV.

### Model Playground

Train regression models using the selected numerical target column:

- Linear Regression
- Polynomial Regression
- Ridge Regression
- Lasso Regression

Configure the test-set proportion and random state. Ridge and Lasso
expose an alpha parameter, while Polynomial Regression exposes the
polynomial degree.

After training, the page displays MAE, RMSE, R² score, the
training/testing row counts, feature count, and a table of actual
values, predictions, and residuals.

### Model Evaluation

Evaluate the latest trained model with:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R² score.
- Actual-versus-predicted scatterplot.
- Residuals-versus-predicted plot.
- Residual distribution histogram.
- Mean, median, and maximum absolute prediction error.
- A table of the ten largest prediction errors.
- A brief interpretation based on the R² score.

### Prediction Studio

Prediction Studio is currently **on hold** and has not yet been
implemented.

## Tech Stack

- **Python** --- application logic.
- **Streamlit** --- interactive web interface.
- **Pandas** --- dataset loading and manipulation.
- **NumPy** --- numerical operations.
- **Scikit-learn** --- preprocessing, transformations, regression
  models, and model training.
- **Plotly** --- interactive EDA charts.
- **Matplotlib** --- model evaluation plots.

## Project Structure

The application entry point is `app.py`. Reusable functionality is
organized into modules under `src/`.

```text
ML-Studio/
├── app.py
├── src/
│   ├── core/
│   │   └── session_state.py
│   ├── data/
│   │   ├── analyzer.py
│   │   ├── exporter.py
│   │   ├── loader.py
│   │   ├── preview.py
│   │   ├── processor.py
│   │   └── visualizer.py
│   ├── models/
│   │   └── regression.py
│   └── preprocessing/
│       ├── binning.py
│       ├── column_transformer.py
│       ├── duplicates.py
│       ├── encoder.py
│       ├── function_transformer.py
│       ├── imputer.py
│       ├── ordinal_encoder.py
│       ├── pipeline_builder.py
│       ├── power_transformer.py
│       └── scaler.py
└── README.md
```

_The tree above describes the expected module organization; your local
project may contain additional files._

## Installation

### Requirements

- Python 3.10 or newer recommended.
- A virtual environment or Conda environment is recommended.

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd ML-Studio
```

Replace `<your-repository-url>` with the URL of your GitHub repository.

### 2. Create and activate an environment

Using Conda:

```bash
conda create -n ml-studio python=3.11
conda activate ml-studio
```

Or using `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn plotly matplotlib
```

If your other project modules import additional packages, install those
dependencies as well.

### 4. Run ML Studio

Run this command from the project root, where `app.py` is located:

```bash
streamlit run app.py
```

Streamlit will display a local address in the terminal. Open that
address in your browser.

## How to Use

1.  Launch ML Studio.
2.  Upload a CSV file using the shared uploader in the sidebar.
3.  Open **Data Explorer** to inspect the dataset and download its
    analysis report.
4.  Use **EDA** to examine distributions, correlations, and feature
    relationships.
5.  Use **Preprocessing Lab** to clean and transform the working
    dataset.
6.  Use **Pipeline Builder** to create and preview a set of column
    transformations.
7.  Open **Model Playground**, select a numerical target and regression
    algorithm, configure the training options, and train a model.
8.  Open **Model Evaluation** to inspect model metrics, prediction
    plots, residuals, and large prediction errors.

The uploaded dataset is shared across pages using Streamlit session
state. The original dataset and the working dataset are stored
separately, allowing preprocessing changes to be reset.

## Current Scope and Notes

- The current modeling interface focuses on **regression** and
  requires a numerical target column.
- At least five rows are required by the Model Playground interface.
- Model performance depends on data quality, feature selection,
  preprocessing, and the train/test split.
- The Pipeline Builder currently fits the selected transformations to
  the active working dataset and displays/downloads the transformed
  result.
- The Model Playground includes an option to use a preprocessing
  pipeline when one is available in session state. The integration
  between a pipeline created in Pipeline Builder and model training
  may need further development.
- Prediction Studio is intentionally on hold.
- Model deployment and production serving are not currently included.

## Roadmap

- [x] Shared CSV upload and dataset state across pages.
- [x] Dataset exploration and analysis report.
- [x] Exploratory data visualizations.
- [x] Data preprocessing operations.
- [x] Column transformation builder and transformed-data preview.
- [x] Linear Regression.
- [x] Polynomial Regression.
- [x] Ridge Regression.
- [x] Lasso Regression.
- [x] Regression model evaluation and residual analysis.
- [ ] Complete reusable pipeline integration with model training.
- [ ] Prediction Studio.
- [ ] Model export and deployment workflow.
- [ ] Classification algorithms and evaluation tools.

## Contributing

Suggestions, bug reports, and improvements are welcome. When reporting a
bug, include:

- A short description of the issue.
- Steps to reproduce it.
- The relevant error message or traceback.
- A small sample dataset, if it is safe to share.

## License

No license has been specified yet. Add a `LICENSE` file before
distributing the project under an open-source license or defining reuse
permissions.
