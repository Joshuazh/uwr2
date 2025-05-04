import json
from ..models.predefined import predefined_models


# Interfaces provided for large language model calls. The returned data is usually in string or JSON format.
# Interfaces provided for large language model calls. The returned data is usually in string or JSON format.

def get_predefined_models():
    """
    Returns a JSON string containing the list of class names
    from the models defined in models.predefined.predefined_models.
    """
    # Assuming predefined_models is an iterable (e.g., list, tuple, dict values) of class objects
    if isinstance(predefined_models, dict):
        # If it's a dictionary, get names from the class objects in values
        model_names = [model_cls.__name__ for model_cls in predefined_models.values()]
    else:
        # Otherwise, assume it's a list or tuple of class objects
        model_names = [model_cls.__name__ for model_cls in predefined_models]

    return json.dumps(model_names)
