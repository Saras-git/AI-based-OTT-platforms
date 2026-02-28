"""
Explainable AI Module using SHAP
Provides feature importance and SHAP visualizations
"""
import os
import logging
import numpy as np
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')
STATIC_DIR = os.path.join(BASE_DIR, '..', 'static', 'images')

FEATURE_NAMES = [
    'Platform', 'Content Type', 'Release Year', 'Duration',
    'Rating Score', 'Description Length', 'Has Cast', 'Has Director',
    'Num Countries', 'Num Genres', 'Content Age', 'Is Recent', 'Decade'
]

FEATURE_COLS = [
    'platform_encoded', 'type_encoded', 'release_year', 'duration_numeric',
    'rating_score', 'description_length', 'has_cast', 'has_director',
    'num_countries', 'num_genres', 'content_age', 'is_recent', 'decade'
]


def get_shap_explanation(features_dict, models=None):
    """
    Get SHAP-style feature importance for a specific prediction
    Returns feature contributions as a dict
    """
    if models is None:
        from ml.prediction import load_prediction_model
        models = load_prediction_model()
    
    model = models.get('model')
    scaler = models.get('scaler')
    
    if model is None:
        return get_mock_shap_explanation(features_dict)
    
    try:
        import shap
        
        # Build feature vector
        feature_vector = [float(features_dict.get(col, 0)) for col in FEATURE_COLS]
        X = np.array(feature_vector).reshape(1, -1)
        X_scaled = scaler.transform(X) if scaler else X
        
        # Extract base estimator
        try:
            if hasattr(model, 'estimators_'):
                for name, est in model.estimators_:
                    if name == 'rf':
                        base_model = est
                        break
                else:
                    base_model = model.estimators_[0]
            else:
                base_model = model
        except Exception:
            base_model = model
        
        explainer = shap.TreeExplainer(base_model)
        shap_values = explainer.shap_values(X_scaled)
        
        # Get values for the predicted class
        pred_class = int(base_model.predict(X_scaled)[0])
        
        if isinstance(shap_values, list):
            sv = shap_values[pred_class][0]
        else:
            sv = shap_values[0]
        
        contributions = {}
        for name, val in zip(FEATURE_NAMES, sv):
            contributions[name] = round(float(val), 4)
        
        return contributions
    
    except Exception as e:
        logger.warning(f"SHAP failed: {e}. Using mock explanation.")
        return get_mock_shap_explanation(features_dict)


def get_mock_shap_explanation(features_dict):
    """Generate mock SHAP-style explanation when SHAP is unavailable"""
    # Heuristic importance weights
    base_weights = {
        'Platform': 0.12,
        'Content Type': 0.08,
        'Release Year': 0.15,
        'Duration': 0.10,
        'Rating Score': 0.14,
        'Description Length': 0.09,
        'Has Cast': 0.08,
        'Has Director': 0.07,
        'Num Countries': 0.05,
        'Num Genres': 0.06,
        'Content Age': 0.06,
        'Is Recent': 0.08,
        'Decade': 0.04
    }
    
    # Add small variation
    np.random.seed(hash(str(features_dict)) % 2**32)
    result = {}
    for name, weight in base_weights.items():
        noise = np.random.uniform(-0.03, 0.03)
        result[name] = round(weight + noise, 4)
    
    return result


def get_global_feature_importance(models=None):
    """Get global feature importance from the trained model"""
    if models is None:
        from ml.prediction import load_prediction_model
        models = load_prediction_model()
    
    model = models.get('model')
    
    if model is None:
        # Return mock importances
        return {
            'Release Year': 0.18,
            'Rating Score': 0.15,
            'Duration': 0.13,
            'Description Length': 0.11,
            'Platform': 0.10,
            'Content Age': 0.09,
            'Num Genres': 0.08,
            'Content Type': 0.06,
            'Has Cast': 0.05,
            'Has Director': 0.05,
            'Is Recent': 0.05,
            'Num Countries': 0.04,
            'Decade': 0.03
        }
    
    try:
        if hasattr(model, 'estimators_'):
            for name, est in model.estimators_:
                if name == 'rf':
                    base = est
                    break
            else:
                base = model.estimators_[0]
        else:
            base = model
        
        importances = base.feature_importances_
        result = {}
        for name, imp in zip(FEATURE_NAMES, importances):
            result[name] = round(float(imp), 4)
        
        return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))
    
    except Exception as e:
        logger.error(f"Error getting importances: {e}")
        return get_global_feature_importance(models={'model': None})


if __name__ == '__main__':
    from ml.prediction import load_prediction_model
    models = load_prediction_model()
    
    test_features = {
        'platform_encoded': 0, 'type_encoded': 1, 'release_year': 2021,
        'duration_numeric': 120, 'rating_score': 4, 'description_length': 200,
        'has_cast': 1, 'has_director': 1, 'num_countries': 2, 'num_genres': 3,
        'content_age': 3, 'is_recent': 1, 'decade': 2020
    }
    
    contributions = get_shap_explanation(test_features, models)
    print("SHAP contributions:", json.dumps(contributions, indent=2))
    
    importance = get_global_feature_importance(models)
    print("\nGlobal importance:", json.dumps(importance, indent=2))
