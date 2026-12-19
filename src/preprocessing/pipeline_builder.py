from sklearn.pipeline import Pipeline


def build_pipeline(steps):
    pipeline = Pipeline(
        steps=steps
    )

    return pipeline