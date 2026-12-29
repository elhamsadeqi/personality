# personality
A Machine Learning project that analyzes behavioral and social data to predict personality types (Introvert or Extrovert) using Python and Logistic Regression.
----------
 Personality Prediction | تشخیص تیپ شخصیتی

 About Project

This project focuses on analyzing behavioral and social activity data to predict personality types using Machine Learning.

The main goal is to classify individuals into two personality groups:

- Introvert (درون‌گرا)
- Extrovert (برون‌گرا)

The project uses Python, Data Analysis, Data Visualization, and Logistic Regression to explore patterns and build a classification model.

📊 Dataset Information

The dataset contains 2,900 rows and 8 columns, including behavioral and social features.

Feature| Description
Time_spent_Alone| Time spent alone
Stage_fear| Fear of public speaking
Social_event_attendance| Social event participation
Going_outside| Frequency of going outside
Drained_after_socializing| Feeling tired after socializing
Friends_circle_size| Number of friends
Post_frequency| Social media posting frequency
Personality| Target variable

🛠️ Technologies & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

🔍 Project Workflow

1. Loading and exploring the dataset
2. Checking missing values and duplicate records
3. Data cleaning and preprocessing
4. Exploratory Data Analysis (EDA)
5. Data visualization and correlation analysis
6. Encoding categorical variables
7. Splitting data into training and testing sets
8. Feature scaling using StandardScaler
9. Training a Logistic Regression model
10. Model evaluation using:

- Accuracy Score
- Classification Report
- Confusion Matrix

11. Comparing the model with a Dummy Classifier baseline

📈 Model Performance

The Logistic Regression model achieved:

- Accuracy: 93%

The model was evaluated on the test dataset using classification metrics and a confusion matrix.

A Dummy Classifier was also used as a baseline, achieving approximately 57% accuracy.

⚙️ Installation & Usage

First, install the required libraries:

pip install numpy pandas matplotlib seaborn scikit-learn jupyter

Clone the repository:

git clone YOUR_REPOSITORY_URL

Navigate to the project folder:

cd personality-prediction

Make sure the dataset file "personality_dataset.csv" is located in the correct directory.

Run Jupyter Notebook:

jupyter notebook

Open the "personality.ipynb" file and execute the cells in order.

⚠️ Important Notes & Error Prevention

To avoid common errors and ensure the project runs correctly, consider the following points:

1. Dataset Path

Make sure "personality_dataset.csv" exists in the project directory. If the file is in another folder, update the CSV path accordingly.

2. Missing Values

Check missing values before training the model. The project currently removes rows containing missing values using "dropna()".

3. Duplicate Records

Duplicate rows should be checked and handled before model training.

4. Categorical Encoding

Convert categorical values into numerical values before calculating correlations or training the model.

For example:

df['Personality'] = df['Personality'].map({
    'Extrovert': 1,
    'Introvert': 0
})

Make sure the original text values match the mapping keys exactly. Otherwise, missing values ("NaN") may be created.

5. Avoid Data Leakage

Always split the dataset before applying StandardScaler.

Correct approach:

x_train_s = scaler.fit_transform(x_train)
x_test_s = scaler.transform(x_test)

Never use "fit_transform()" separately on the test dataset.

6. Feature and Target Separation

Make sure the target column ("Personality") is removed from the input features to prevent data leakage.

7. Execute Notebook Cells in Order

Run the notebook from top to bottom. Restart the kernel and run all cells if variables or previous executions cause unexpected errors.

8. Library Compatibility

If you encounter import errors or missing packages, install the required libraries in the same Python environment used by Jupyter Notebook.

9. Dataset Structure

Check that the dataset contains all required columns and that column names match the notebook code exactly.

💡Additional Notes

- The train-test split uses "random_state=42" for reproducibility.
- - Stratified sampling is used to preserve class proportions.
- StandardScaler is applied to numerical features.
- The Dummy Classifier provides a baseline for evaluating model performance.
- Model accuracy alone does not provide a complete picture; precision, recall, F1-score, and the confusion matrix should also be considered.

 Author

Created as a Machine Learning practice project using Python and Scikit-learn.
- -----------
پیش‌بینی تیپ شخصیتی با یادگیری ماشین

معرفی پروژه

در این پروژه با استفاده از زبان پایتون و الگوریتم‌های یادگیری ماشین، داده‌های رفتاری و اجتماعی افراد تحلیل شده و تیپ شخصیتی آن‌ها در دو گروه درون‌گرا (Introvert) و برون‌گرا (Extrovert) پیش‌بینی می‌شود.

ابزارها و کتابخانه‌ها

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

مراحل انجام پروژه

1. بارگذاری و بررسی اولیه داده‌ها
2. بررسی داده‌های گمشده و تکراری
3. پاک‌سازی و آماده‌سازی داده‌ها
4. تحلیل اکتشافی داده‌ها (EDA)
5. مصورسازی داده‌ها و بررسی همبستگی ویژگی‌ها
6. تبدیل داده‌های متنی به عددی (Encoding)
7. تقسیم داده‌ها به دو بخش آموزش و آزمون
8. استانداردسازی ویژگی‌ها با StandardScaler
9. آموزش مدل Logistic Regression
10. ارزیابی عملکرد مدل با معیارهای مختلف
11. مقایسه عملکرد مدل با Dummy Classifier

نکات تکمیلی و جلوگیری از خطا

- قبل از اجرای مدل، وجود داده‌های گمشده را بررسی کنید.
- مسیر فایل CSV باید با محل قرارگیری دیتاست مطابقت داشته باشد.
- نام ستون‌های دیتاست باید دقیقاً با نام‌های استفاده‌شده در کد یکسان باشد.
- مقادیر متنی مانند Yes و No باید قبل از آموزش مدل به مقادیر عددی تبدیل شوند.
- پس از Encoding، داده‌ها را از نظر ایجاد مقادیر NaN بررسی کنید.
- برای جلوگیری از نشت اطلاعات (Data Leakage)، ابتدا داده‌ها را به آموزش و آزمون تقسیم کنید و سپس StandardScaler را فقط روی داده‌های آموزش Fit کنید.
- برای داده‌های آزمون فقط از متد Transform استفاده کنید.
- سلول‌های نوت‌بوک را به ترتیب اجرا کنید تا از خطاهای مربوط به متغیرهای تعریف‌نشده جلوگیری شود.
- کتابخانه‌های موردنیاز باید در همان محیط پایتونی نصب شوند که Jupyter Notebook از آن استفاده می‌کند.
- برای تکرارپذیری نتایج، از random_state ثابت استفاده کنید.

نصب کتابخانه‌ها

pip install numpy pandas matplotlib seaborn scikit-learn jupyter

نحوه اجرا

ابتدا مخزن را دریافت کنید، سپس دیتاست را در مسیر مناسب قرار دهید و فایل نوت‌بوک را در Jupyter Notebook اجرا کنید.

نتیجه پروژه

مدل Logistic Regression در اجرای فعلی به دقت حدود ۹۳ درصد رسیده است. همچنین برای مقایسه بهتر عملکرد مدل، از Dummy Classifier به‌عنوان مدل پایه استفاده شده است.

این پروژه با هدف تمرین مراحل تحلیل داده، پیش‌پردازش و پیاده‌سازی الگوریتم‌های یادگیری ماشین توسعه داده شده است.
