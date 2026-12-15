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

The target variable was "Late_delivery_risk":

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

The dataset was split approximately 80/20 into training and testing data using "GroupShuffleSplit", grouped by Order Id.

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

Random Forest was selected as a comparison model to investigate whether a tree-based approach could identify more complex relationships between the variables.

Both models were evaluated using unseen test data.

### Model Performance

Recall was selected as the primary evaluation metric.

From a supply chain perspective, failing to identify a late delivery could mean missing an opportunity to intervene before the delay occurs.

Precision and F1-score were also reviewed to understand the potential impact of false predictions.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 69% | 68% |
| Recall | 54.23% | 58.42% |
| Precision | 84.32% | 77.02% |
| F1-score | 66.01% | 66.44% |
| Missed Late Deliveries | 9,002 | 8,179 |
| False Positives | 1,983 | 3,429 |

Random Forest achieved the higher recall score, identifying 823 more late-delivery records than Logistic Regression.

However, this improvement also resulted in 1,446 additional false positives.

This demonstrates the importance of balancing the ability to identify potential delays against the additional workload created by unnecessary alerts.

## Feature Importance

The Random Forest model was also used to identify which variables contributed most to its predictions.

![Random Forest Feature Importance](Outputs/Random_Forest_Top10_Features.png)

The most important features included:

| Feature | Importance Score |
|---|---:|
| Scheduled Shipping Days | 0.298 |
| Standard Class Shipping | 0.258 |
| Sales | 0.096 |
| Second Class Shipping | 0.052 |
| Order Item Quantity | 0.045 |

Shipping-related variables had the highest importance scores.

However, scheduled shipping days and shipping method were closely related, which makes interpreting their individual importance more difficult.

Feature importance represents the contribution of variables within the model and does not establish causation.

## Limitations

Several limitations were identified during the project.

**Historical Data**

The dataset represents historical supply chain activity and may not reflect current operating conditions or other industries.

**Cancelled Shipments**

7,754 records were classified as cancelled shipments but had a late-delivery risk value of 0.

This means cancelled shipments were grouped with records that were not delivered late, which could affect the interpretation of the results.

**Model Performance**

Neither model identified every late delivery. Further improvements would be required before using the models in a live operational environment.

**Feature Relationships**

Shipping method and scheduled shipping days contained overlapping information, which may affect the interpretation of feature importance.

**Ethics and Data Privacy**

The dataset contained customer information that was not required for modelling. These fields were excluded from the selected predictors.

Any operational implementation would require appropriate data protection, access controls and human oversight.

## Future Improvements

Potential improvements include:

- Testing different prediction thresholds
- Comparing performance against a simple baseline model
- Testing the effect of excluding cancelled shipments
- Removing overlapping features to assess their impact
- Evaluating the models using more recent data
- Further investigating model performance across different customer groups and regions

## Conclusion

This project demonstrated how historical supply chain data can be used to identify delivery-performance patterns and develop predictive models.

Shipping-related variables showed the strongest relationship with late-delivery risk, and Random Forest achieved a higher recall score than Logistic Regression.

However, the results also highlighted the importance of preventing data leakage, understanding model limitations and considering the operational impact of false predictions.

The models would require further testing before being used in a live supply chain environment.

## Project Files

- `dataco_analysis.py` - Python script containing data preparation, exploratory analysis and predictive modelling.
- `Outputs/` - Visualisations generated during the analysis.

The original dataset is available through Kaggle and is not included in this repository.

## Author

NerevarDS
Supply Chain Analytics Manager | BSc (Hons) Data Science Degree Apprentice
