from autogluon.tabular import TabularDataset, TabularPredictor
train_data = TabularDataset(
    "https://autogluon.s3.amazonaws.com/datasets/Inc/train.csv"
)
test_data = TabularDataset(
    "https://autogluon.s3.amazonaws.com/datasets/Inc/test.csv"
)

label = "class"

#Define hyperparameters - search space
# For AutoGluon hyperparameter tuning, avoid passing raw lists as
# parameter values (some internal checks expect scalars). Provide
# a list of candidate hyperparameter dictionaries for each model so
# AutoGluon can try each configuration during tuning.
hyperparameters = {
    "GBM": [
        {"num_boost_round": 100, "learning_rate": 0.05, "max_depth": 6},
        {"num_boost_round": 200, "learning_rate": 0.1,  "max_depth": 8},
    ],
    "CAT": [
        {"iterations": 200},
        {"iterations": 400},
    ],
}
#train with hyperparameters
predictor = TabularPredictor(
    label=label,
    eval_metric="accuracy"
).fit(
    train_data=train_data,
    hyperparameters=hyperparameters,
    hyperparameter_tune_kwargs={
        "searcher": "random",
        "scheduler": "local",
        "num_trials": 10
    },
    time_limit=300
)
#inspect leaderboard
leaderboard = predictor.leaderboard(test_data, silent=True)
print(leaderboard)

#inference
predictions = predictor.predict(test_data)
print(predictions.head())

