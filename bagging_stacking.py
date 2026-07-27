from autogluon.tabular import TabularDataset, TabularPredictor

# Load a small built-in dataset
train_data = TabularDataset(
    "https://autogluon.s3.amazonaws.com/datasets/Inc/train.csv"
)
test_data = TabularDataset(
    "https://autogluon.s3.amazonaws.com/datasets/Inc/test.csv"
)

label = "class"

# Train with explicit bagging and stacking
predictor = TabularPredictor(label=label).fit(
    train_data=train_data,
    num_bag_folds=3,     # Enables bagging
    num_stack_levels=1,  # Enables stacking
    time_limit=300
)

# Inspect ensemble behavior
print(predictor.leaderboard(test_data, silent=True)[
    ["model", "stack_level", "score_val"]
])
