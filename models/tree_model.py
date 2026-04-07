from sklearn.tree import DecisionTreeRegressor

def train_tree_model(X_train, y_train):
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)
    return model