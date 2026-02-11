# Student Performance Prediction Project

This project predicts student performance using a hybrid Machine Learning approach, combining classification and regression models. It includes a Django web application for user interaction and a Jupyter Notebook for data analysis.

## Features

-   **Hybrid Model**: Uses a `RandomForestClassifier` to categorize performance (Poor, Average, Good, Excellent) and category-specific `RandomForestRegressor`s for precise score prediction.
-   **Validation Logic**: Implements realistic constraints and penalties (e.g., penalties for lack of sleep or unrealistic study/sleep combinations).
-   **Web Interface**: A user-friendly form to input student data and get predictions.
-   **REST API**: An API endpoint for programmatic access to predictions.
-   **Data Analysis**: Comprehensive EDA and model sensitivity analysis in a Jupyter Notebook.

## Project Structure

-   `performance/`: Django app containing the model logic, views, and API.
    -   `train_model.py`: Script to train and save the model.
    -   `predictor.py`: Custom `StudentPerformancePredictor` class implementation.
    -   `views.py`: API endpoint implementation.
    -   `ui_views.py`: Web interface view.
-   `Student_Performance_Analysis.ipynb`: Jupyter Notebook for dataset exploration and model evaluation.
-   `manage.py`: Django command-line utility.

## Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install Dependencies:**
    Make sure you have Python installed. Install the required packages (create a virtual environment recommended):
    ```bash
    pip install django djangorestframework pandas numpy scikit-learn seaborn matplotlib joblib
    ```

3.  **Train the Model:**
    Before running the server, you need to train the model.
    ```bash
    python -m performance.train_model
    ```
    This command generates a sample dataset (if `StudentPerformance.csv` is missing), trains the model, and saves it to `performance/model.pkl`.

4.  **Run the Django Server:**
    ```bash
    python manage.py migrate
    python manage.py runserver
    ```

## Usage

### Web Interface
Access the web interface at `http://127.0.0.1:8000/predict/` (or the configured URL for `predict_form`) to input data interactively.

### API Usage
Send a POST request to `http://127.0.0.1:8000/api/predict/` (check `urls.py` for exact path) with the following JSON structure:

```json
{
    "hours_studied": 7,
    "previous_scores": 85,
    "extracurricular": true,
    "sleep_hours": 8,
    "sample_papers": 5
}
```

### Jupyter Notebook
Run the notebook to explore the data and model behavior:
```bash
jupyter notebook Student_Performance_Analysis.ipynb
```

## Model Logic
The model considers:
-   **Hours Studied**
-   **Previous Scores**
-   **Extracurricular Activities**
-   **Sleep Hours**
-   **Sample Question Papers Practiced**

It applies logical penalties for extreme cases, such as "all-nighters" (0-1 hours of sleep) or physically impossible schedules (e.g., 25 hours of activity in a day).
