# Predicting Delivery Performance Using the DataCo Supply Chain Dataset

## Project Overview

This project investigates the factors associated with late deliveries using the DataCo Smart Supply Chain dataset.

Late deliveries can negatively affect customer satisfaction and create difficulties for supply chain planning. Identifying potential delivery risks at the order placement stage could help businesses prioritise follow-up activities and take action before delays occur.

Using Python, I explored historical order data to identify patterns in delivery performance and developed two machine learning models to predict late-delivery risk.

The project was completed as part of my BSc (Hons) Data Science Degree Apprenticeship.

## Dataset

**Source:** DataCo Smart Supply Chain for Big Data Analysis (Kaggle)

[View the original dataset on Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)

The dataset contains:

- 180,519 order-line records
- 53 original columns
- 65,752 unique orders
- Historical customer orders, shipping information, product categories and geographical information

The target variable was `Late_delivery_risk`:

- 0 = No late-delivery risk recorded
- 1 = Late delivery recorded

Overall, 54.83% of records were classified as late-delivery risk.

## Tools and Technologies

The analysis was completed using:

- **Python:** Data analysis and predictive modelling
- **Visual Studio Code:** Development environment
- **pandas:** Data loading, preparation and analysis
- **Matplotlib:** Data visualisation
- **scikit-learn:** Machine learning and model evaluation

Python was selected because it provided a repeatable approach to analysing a large dataset, compared with using Excel alone.

## Project Methodology

### 1. Data Quality and Preparation

Initial checks included:

- Reviewing missing values
- Checking for duplicate records
- Reviewing data types
- Converting order dates to datetime
- Identifying the difference between order lines and unique orders

No exact duplicate rows were identified.

Several columns contained missing values, including Order Zipcode and Product Description. These were not required for the predictive models.

### 2. Preventing Target Leakage

An important consideration was preventing target leakage, where a model uses information that would not be available when making a prediction.

The following fields were excluded from the predictive models:

- Delivery Status
- Days for shipping (real)
- Shipping date

The models were developed using selected order information available at the order placement stage.

The dataset was split approximately 80/20 into training and testing data using `GroupShuffleSplit`, grouped by Order Id.

This ensured that order lines belonging to the same order were not included in both training and testing data.

### 3. Exploratory Data Analysis

Exploratory analysis investigated late-delivery risk across:

- Shipping methods
- Product categories
- Order regions
- Overall delivery performance

Bar charts were selected to make comparisons between categories straightforward.

## Key Findings

### Overall Late-Delivery Risk

The dataset showed:

- 54.83% of records classified as late risk
- 45.17% classified as not late risk

![Overall Late Delivery Risk](Outputs/overall_risk.png)

### Shipping Method Analysis

Shipping method showed the largest differences in late-delivery risk.

| Shipping Method | Late-Delivery Risk |
|---|---:|
| First Class | 95.32% |
| Second Class | 76.63% |
| Same Day | 45.74% |
| Standard Class | 38.07% |

![Late Delivery Risk by Shipping Method](Outputs/shipping_risk.png)

First Class had the highest late-delivery risk, while Standard Class had the lowest.

Each shipping method also had a fixed number of scheduled shipping days. This meant that shipping method and scheduled shipping days contained similar information, which was considered when interpreting the predictive models.

### Product Category Analysis

The ten largest product categories showed relatively small differences in late-delivery risk, generally between 54.5% and 56.1%.

![Late Delivery Risk by Product Category](Outputs/category_risk.png)

This suggested that product category had a less noticeable relationship with late-delivery risk than shipping method.

### Regional Analysis

The ten largest order regions also showed relatively small differences in late-delivery risk, ranging from approximately 53.1% to 56.3%.

![Late Delivery Risk by Region](Outputs/region_risk.png)

These results suggested that geographical region was not as strongly associated with late-delivery risk as shipping method in the initial analysis.

## Predictive Modelling

Two machine learning models were developed.

### Logistic Regression

Logistic Regression was selected as a baseline model because it provides a relatively straightforward approach to binary classification.

Numerical variables were standardised to improve model convergence.

### Random Forest

Random Forest was selected as a comparison model to investigate whether a tree-based approach
