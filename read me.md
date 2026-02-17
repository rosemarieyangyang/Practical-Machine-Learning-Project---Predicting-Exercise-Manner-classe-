---
title: "Practical Machine Learning Project - Predicting Exercise Manner (classe)"
author: "Rosemarie Saligue"
date: "`r Sys.Date()`"
output:
  html_document:
    toc: true
    toc_depth: 2
    number_sections: true
---

## 1. Objective

The goal of this project is to predict the manner in which participants performed the barbell lift exercise.
The outcome variable is **`classe`** in the training dataset. All other variables may be used as predictors.

This report describes the preprocessing choices, the cross-validation strategy, an estimate of out-of-sample
error, and the final predictions for the 20 test cases.

## 2. Setup (Libraries)

```{r setup, include=FALSE}
knitr::opts_chunk$set(echo = TRUE, message = FALSE, warning = FALSE)

# Install missing packages for reproducibility
pkgs <- c("caret", "randomForest")
to_install <- pkgs[!(pkgs %in% installed.packages()[, "Package"])]
if (length(to_install) > 0) install.packages(to_install, dependencies = TRUE)

library(caret)
library(randomForest)
```

## 3. Load the Data

load the training and test datasets directly from the course URLs. Missing values include `"NA"`,
blanks, and `"#DIV/0!"`.

```{r load-data}
train_url <- "https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv"
test_url  <- "https://d396qusza40orc.cloudfront.net/predmachlearn/pml-testing.csv"

train_raw <- read.csv(train_url, na.strings = c("NA", "", "#DIV/0!"))
test_raw  <- read.csv(test_url,  na.strings = c("NA", "", "#DIV/0!"))

dim(train_raw)
dim(test_raw)
```

## 4. Data Cleaning and Preprocessing

This dataset contains many predictors with mostly missing values, plus identifier/timestamp fields that
are not useful for prediction. I apply the following preprocessing:

1. Remove predictors with more than 95% missing values (based on training data).
2. Remove identifier/timestamp fields.
3. Remove near-zero variance predictors.
4. Ensure training and test sets have the same predictor columns.

```{r preprocess}
# 1) Remove columns with too many NAs in TRAIN (>95% missing)
na_prop <- sapply(train_raw, function(x) mean(is.na(x)))
keep_cols <- names(na_prop[na_prop < 0.95])

# Separate predictors vs outcome
predictor_cols <- setdiff(keep_cols, "classe")

# Ensure predictor columns exist in test data (avoid "undefined columns selected")
predictor_cols <- intersect(predictor_cols, names(test_raw))

# Build cleaned datasets (train keeps 'classe'; test does not have 'classe')
train_clean <- train_raw[, c(predictor_cols, "classe")]
test_clean  <- test_raw[, predictor_cols]

# 2) Remove identifier / timestamp columns (if present)
id_cols <- c(
  "X", "user_name", "raw_timestamp_part_1", "raw_timestamp_part_2",
  "cvtd_timestamp", "new_window", "num_window"
)
id_cols <- intersect(names(train_clean), id_cols)

train_clean <- train_clean[, setdiff(names(train_clean), id_cols)]
test_clean  <- test_clean[, setdiff(names(test_clean), id_cols)]

# 3) Remove near-zero variance predictors (exclude outcome)
nzv <- nearZeroVar(train_clean[, setdiff(names(train_clean), "classe")], saveMetrics = TRUE)
nzv_cols <- rownames(nzv)[nzv$nzv]

train_clean <- train_clean[, setdiff(names(train_clean), nzv_cols)]
test_clean  <- test_clean[, setdiff(names(test_clean), nzv_cols)]

# 4) Ensure outcome is factor
train_clean$classe <- as.factor(train_clean$classe)

# Confirm dimensions after cleaning
dim(train_clean)
dim(test_clean)
```

## 5. Model Building with Cross-Validation

I split the cleaned training data into 70% training and 30% validation.
A Random Forest model is trained using 5-fold cross-validation on the training subset.

Random Forest is used because it captures nonlinear relationships and interactions well and typically
performs strongly on high-dimensional sensor data.

```{r model-train}
set.seed(123)
inTrain <- createDataPartition(train_clean$classe, p = 0.70, list = FALSE)
train_set <- train_clean[inTrain, ]
valid_set <- train_clean[-inTrain, ]

ctrl <- trainControl(
  method = "cv",
  number = 5
)

set.seed(123)
rf_model <- train(
  classe ~ .,
  data = train_set,
  method = "rf",
  trControl = ctrl
)

rf_model
```

## 6. Validation Results and Expected Out-of-Sample Error

I evaluate performance on the 30% validation set. The expected out-of-sample error is estimated as:

\[
\text{Out-of-sample error} \approx 1 - \text{Accuracy}
\]

```{r validation}
pred_valid <- predict(rf_model, newdata = valid_set)
cm <- confusionMatrix(pred_valid, valid_set$classe)
cm

accuracy <- as.numeric(cm$overall["Accuracy"])
oos_error <- 1 - accuracy

accuracy
oos_error
```

## 7. Train Final Model and Predict the 20 Test Cases

I train a final Random Forest model on the full cleaned training dataset and generate predictions for
the 20 test cases.

```{r predict-test}
set.seed(123)
final_model <- train(
  classe ~ .,
  data = train_clean,
  method = "rf",
  trControl = ctrl
)

test_pred <- predict(final_model, newdata = test_clean)
test_pred
```

## 8. Optional: Write Prediction Files for Submission

Some versions of the project require 20 separate text files named `problem_id_1.txt` to `problem_id_20.txt`.

```{r write-files, eval=FALSE}
pml_write_files <- function(x) {
  for (i in seq_along(x)) {
    filename <- paste0("problem_id_", i, ".txt")
    write.table(x[i], file = filename, quote = FALSE,
                row.names = FALSE, col.names = FALSE)
  }
}

# Uncomment to generate files in your working directory:

# pml_write_files(test_pred)
```     

## 9. Conclusion

A Random Forest model using 5-fold cross-validation was trained to predict **`classe`**. Validation accuracy
and the derived out-of-sample error estimate are shown above. The final model produced predictions for the
20 test cases for the course quiz.

## Citation

Weight Lifting Exercise Dataset (PUC-Rio HAR group):  
http://web.archive.org/web/20161224072740/http:/groupware.les.inf.puc-rio.br/har
