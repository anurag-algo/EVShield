def sample_training_rows(X, y, max_rows, random_state=42):
    if len(X) <= max_rows:
        return X, y

    minority_label = y.value_counts().idxmin()
    minority_index = y.index[y == minority_label]
    majority_index = y.index[y != minority_label]

    if len(minority_index) >= max_rows:
        selected_index = y.sample(n=max_rows, random_state=random_state).index
    else:
        majority_sample = y.loc[majority_index].sample(
            n=max_rows - len(minority_index),
            random_state=random_state,
        )
        selected_index = minority_index.append(majority_sample.index)

    return X.loc[selected_index], y.loc[selected_index]
