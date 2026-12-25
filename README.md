# Bank Customer Classification

One in five of this bank's 10,000 customers left. I used pandas and scikit-learn to find out who they were, then built two models to predict who goes next. The tuned random forest came out ahead, with 86.5% accuracy and an AUC of 0.863.

[View the project page](https://gambal2.github.io/bank-customer-churn/)

![Bank Customer Classification](Bank_Customer_Churn_Thumbnail.png)

## The project

The Bank of Mavenland is a fictional bank with a familiar problem: customers keep leaving. Its product team wants to protect revenue by keeping more of them, so they asked for a model that flags the people most likely to go.

I started with who was leaving. Age stood out first. The median customer who left was 45, against 36 for those who stayed. Customers in Germany left at about twice the rate of those in France or Spain, and inactive members left far more often than active ones. Having a credit card made almost no difference.

Then I built the models. Logistic regression reached 81.4% accuracy, which sounds fine until you see that guessing "stays" for everyone gets 79.6%. It found only 95 of the 407 customers who left. Lowering the decision threshold from 0.50 to 0.33 raised that to 200, though about half of the customers it flagged would have stayed anyway.

The random forest did better, raising the AUC from 0.791 to 0.863. It leaned mostly on age and number of products. At the default threshold it still misses more than half of the people who leave, so I'd lower that cutoff before anyone used it to plan retention offers.

**Tools:** Python, pandas, scikit-learn, seaborn, Matplotlib

## Objectives, tasks and how I solved them

### Objective 1: Profile and explore the data

**Import the file and set a data type for each column**<br>
I read the CSV and set the types as it loaded. Customer ID became text, because it's a label and nobody needs its average. Country and gender became categories, and the yes/no columns stayed as 1 and 0.

**Check for missing values and calculate min, max and mean**<br>
Nothing was missing and no customer appeared twice. The summary did turn up 59 salaries under 1,000, the lowest being 11.58. I kept them and noted the problem, since they distort any ratio that divides by salary.

**Build a scatterplot matrix of the numeric columns**<br>
The numeric columns barely relate to each other. The one exception is balance and number of products, with a correlation of -0.30. The plot also showed a large group of customers with a zero balance, 36.2% of the total.

**Build box plots of each numeric column by "Exited"**<br>
I drew one plot per column, with customers who stayed next to those who left. Age shows the clearest gap. Credit score, tenure and salary look about the same in both groups.

**Build bar charts of churn rate by category**<br>
I added a dashed line at the 20% average so the high groups are easy to spot. Germany sits at 32%, and inactive members at 27% against 14% for active ones. Customers with two products leave least, at 8%. The rates for three and four products are very high, but only 326 customers have that many.

![Churn rate by country](screenshots/03_objective_1_explore.png)

**What I found:** Age, country and activity set leavers apart.

### Objective 2: Prepare the data for modeling

**Drop columns that aren't suitable for modeling**<br>
I dropped customer ID and surname. They say who someone is, not how they behave, so a model could only memorize them.

**Create "balance_to_income" and "income_v_products"**<br>
The first divides balance by estimated salary. The second divides estimated salary by number of products.

**Find the mean of "balance_to_income"**<br>
The mean is **3.88**, calculated before splitting the data. A few tiny salaries pull it up. The median is only 0.75.

**Create dummy variables for categorical columns**<br>
I turned country and gender into 1/0 columns and dropped one level from each, because the remaining columns already imply it. France and female became the reference groups.

**Split into train and test sets, with 20% in the test set**<br>
That gave me 8,000 customers to train on and 2,000 to test on. I stratified the split so both sets kept the same churn rate, about 20%.

**What I found:** The model gets 13 features, and none of them identify a customer.

### Objective 3: Build and evaluate a logistic regression model

**Fit a logistic regression model on the training data**<br>
Balances run up to 250,000 while some columns are only 0 or 1, so I standardized everything first. I put the scaling in a pipeline so it learned from the training data alone.

**Build a confusion matrix**<br>
At the usual 0.50 cutoff, the model caught 95 of the 407 test customers who left.

**Calculate accuracy, precision, recall and F1**<br>
Accuracy was 81.4%, precision 61.7%, recall 23.3% and F1 0.339. Recall is the number that matters here, and it was poor.

**Plot an ROC curve and calculate AUC**<br>
The AUC was 0.791. Random guessing scores 0.5, so the model does rank customers usefully. The cutoff was holding it back.

**Plot precision and recall against the threshold**<br>
The goal was the highest recall with precision above 50%. I picked the threshold using cross-validation on the training data, which kept the test set for an honest check. It landed at 0.326. On the test set, recall rose to 49.1%, with precision at 50.4%.

![Precision and recall by threshold](screenshots/04_objective_3_logistic_regression.png)

**What I found:** A lower threshold finds twice as many leavers, for a small drop in accuracy (81.4% to 79.8%).

### Objective 4: Fit and tune a random forest model

**Fit a random forest with default hyperparameters**<br>
It scored a perfect 100% on the training data and 86.5% on the test data. That gap told me it was overfitting.

**Use cross validation to tune the hyperparameters**<br>
I tested 24 combinations with 5-fold cross-validation, scored on AUC because only one in five customers leaves. The best had 300 trees, a maximum depth of 10, at least 8 customers in each leaf and half of the features considered at each split.

**Report the final test accuracy and AUC**<br>
Test accuracy was **86.5%** and AUC was **0.863**. Tuning didn't change the accuracy and only nudged AUC up from 0.856. What it did do was cut the overfitting, with training accuracy falling from 100% to 88.8%.

**Build a bar chart of feature importance**<br>
Age (0.321) and number of products (0.226) make up more than half of the total. Balance and activity come next. This shows what the model relies on, not what causes people to leave.

![ROC curves and feature importance](screenshots/05_objective_4_random_forest.png)

**What I found:** The random forest wins, and age and products do most of the work.

## Files

- `Bank_Customer_Churn.ipynb`: the full analysis in pandas, seaborn and scikit-learn
- `index.html`: the project page
- `Bank_Churn.csv`: the dataset, with 10,000 customers
- `Bank_Churn_Data_Dictionary.csv`: what each column means
- `screenshots/`: images of the project page

## Run it yourself

1. Download this repository.
2. Install the libraries with `pip install jupyter pandas scikit-learn seaborn matplotlib`.
3. Open `Bank_Customer_Churn.ipynb` and run the cells. Keep `Bank_Churn.csv` in the same folder.
