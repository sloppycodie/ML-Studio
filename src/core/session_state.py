
import streamlit as st


def initialize_session_state():
    default_state = {
        # Dataset management
        "original_dataset": None,
        "working_dataset": None,
        "dataset_name": None,
        "dataset_version": 0,

        # Preprocessing configuration
        "preprocessing_config": {},
        "preprocessing_pipeline": None,

        # Model management
        "selected_model": None,
        "trained_model": None,
        "evaluation_results": None,
        "model_training_result": None,

        # Workflow management
        "workflow_status": {
            "dataset_loaded": False,
            "preprocessing_configured": False,
            "pipeline_created": False,
            "model_trained": False,
            "model_evaluated": False,
        },
    }

    for key, default_value in default_state.items():
        if key not in st.session_state:
            st.session_state[key] = default_value



def set_dataset(dataset, dataset_name):

    current_dataset = st.session_state.original_dataset
    current_name = st.session_state.dataset_name

    is_new_dataset = (
        current_dataset is None
        or current_name != dataset_name
        or not current_dataset.equals(dataset)
    )

    if not is_new_dataset:
        return

    st.session_state.original_dataset = dataset.copy()
    st.session_state.working_dataset = dataset.copy()
    st.session_state.dataset_name = dataset_name
    st.session_state.dataset_version += 1

    reset_downstream_state()

    st.session_state.workflow_status["dataset_loaded"] = True


def get_dataset():

    return st.session_state.working_dataset


def get_original_dataset():

    return st.session_state.original_dataset


def reset_downstream_state():
    st.session_state.preprocessing_config = {}
    st.session_state.preprocessing_pipeline = None
    st.session_state.model_training_result = None

    st.session_state.selected_model = None
    st.session_state.trained_model = None
    st.session_state.evaluation_results = None

    st.session_state.workflow_status = {
        "dataset_loaded": (
            st.session_state.original_dataset is not None
        ),
        "preprocessing_configured": False,
        "pipeline_created": False,
        "model_trained": False,
        "model_evaluated": False,
    }


def set_preprocessing_config(config):
    """
    Store preprocessing configuration.
    """
    st.session_state.model_training_result = None

    st.session_state.preprocessing_config = config.copy()

    # Previous pipelines and models are no longer valid
    st.session_state.preprocessing_pipeline = None
    st.session_state.trained_model = None
    st.session_state.evaluation_results = None

    st.session_state.workflow_status["preprocessing_configured"] = True
    st.session_state.workflow_status["pipeline_created"] = False
    st.session_state.workflow_status["model_trained"] = False
    st.session_state.workflow_status["model_evaluated"] = False


def get_preprocessing_config():
    """
    Retrieve preprocessing configuration.
    """

    return st.session_state.preprocessing_config


def set_preprocessing_pipeline(pipeline):
    """
    Store the constructed preprocessing pipeline.
    """
    st.session_state.model_training_result = None

    st.session_state.preprocessing_pipeline = pipeline

    st.session_state.workflow_status["pipeline_created"] = True

    # A changed pipeline requires a new model
    st.session_state.trained_model = None
    st.session_state.evaluation_results = None

    st.session_state.workflow_status["model_trained"] = False
    st.session_state.workflow_status["model_evaluated"] = False


def get_preprocessing_pipeline():
    """
    Retrieve the preprocessing pipeline.
    """

    return st.session_state.preprocessing_pipeline


def set_trained_model(model):
    """
    Store a trained model.
    """
    st.session_state.model_training_result = None
    st.session_state.trained_model = model

    st.session_state.workflow_status["model_trained"] = True
    st.session_state.workflow_status["model_evaluated"] = False

    st.session_state.evaluation_results = None


def set_evaluation_results(results):
    """
    Store model evaluation results.
    """

    st.session_state.evaluation_results = results

    st.session_state.workflow_status["model_evaluated"] = True
