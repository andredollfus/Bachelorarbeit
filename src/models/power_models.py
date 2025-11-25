"""
Machine learning models for PV power prediction.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedKFold, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import joblib
from pathlib import Path


class ClearSkyModel:
    """Gradient Boosting model for clear-sky PV prediction."""
    
    def __init__(self, random_state: int = 0):
        self.random_state = random_state
        self.model = None
        self.X_scaler = None
        self.y_scaler = None
        self.feature_cols = None
        
    def prepare_features(self, dfm_base: pd.DataFrame, exclude_cols: set = None) -> list:
        """Get available feature columns."""
        if exclude_cols is None:
            exclude_cols = {
                "pv_w", "snowfall", "snow_depth", "rad_sum",
                "SNF_d", "SND_d", "day"
            }
        
        candidate_feats = [
            "temperature_2m", "temperature_2m_spread", "wind_speed_10m",
            "global_tilted_irradiance", "shortwave_radiation",
            "direct_normal_irradiance", "direct_radiation", "diffuse_radiation",
            "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
        ]
        
        feature_cols = [
            c for c in candidate_feats
            if (c in dfm_base.columns) and (c not in exclude_cols)
        ]
        
        if not feature_cols:
            raise ValueError("No meteorological features available.")
        
        return feature_cols
    
    def train(self, dfm_base: pd.DataFrame, n_iter: int = 25, n_jobs: int = -1):
        """
        Train clear-sky model on snow-free hours.
        
        Args:
            dfm_base: Merged PV-weather dataframe
            n_iter: Number of RandomizedSearch iterations
            n_jobs: Number of parallel jobs
        """
        # Get snow-free data
        snow_free_df = dfm_base[dfm_base["is_snow_free"]].copy()
        
        # Prepare features
        self.feature_cols = self.prepare_features(dfm_base)
        X_train_raw = snow_free_df[self.feature_cols]
        y_train_raw = snow_free_df["pv_w"]
        
        # Scale
        self.X_scaler = MinMaxScaler()
        self.y_scaler = MinMaxScaler()
        X_train = self.X_scaler.fit_transform(X_train_raw)
        y_train = self.y_scaler.fit_transform(
            y_train_raw.values.reshape(-1, 1)
        ).ravel()
        
        # Build pipeline
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("gbt", GradientBoostingRegressor(random_state=self.random_state))
        ])
        
        # Hyperparameter search
        cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=self.random_state)
        param_dist = {
            "gbt__n_estimators": [200, 300, 400, 500, 700],
            "gbt__learning_rate": [0.03, 0.05, 0.07, 0.1],
            "gbt__max_depth": [2, 3, 4],
            "gbt__min_samples_leaf": [1, 3, 5, 10],
            "gbt__subsample": [0.7, 0.8, 0.9, 1.0],
            "gbt__max_features": [None, "sqrt", 0.5]
        }
        
        rs = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=self.random_state,
            n_jobs=n_jobs,
            verbose=0
        )
        
        rs.fit(X_train, y_train)
        self.model = rs.best_estimator_
        
        # Retrain on all snow-free data
        self.model.fit(X_train, y_train)
        
        # Return CV metrics
        cv_rmse = float(np.sqrt(-rs.best_score_))
        cv_mape = float(np.mean([
            mean_absolute_percentage_error(y_train[test], rs.predict(X_train[test]))
            for _, test in cv.split(X_train)
        ]))
        
        return {"cv_rmse": cv_rmse, "cv_mape": cv_mape}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict clear-sky PV power."""
        X_scaled = self.X_scaler.transform(X[self.feature_cols])
        y_pred_norm = self.model.predict(X_scaled)
        return self.y_scaler.inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()
    
    def save(self, path: str):
        """Save model to disk."""
        joblib.dump({
            'model': self.model,
            'X_scaler': self.X_scaler,
            'y_scaler': self.y_scaler,
            'feature_cols': self.feature_cols
        }, path)
    
    def load(self, path: str):
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data['model']
        self.X_scaler = data['X_scaler']
        self.y_scaler = data['y_scaler']
        self.feature_cols = data['feature_cols']


class SnowCoverModel:
    """Huber regression model for snow-cover PV prediction."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.pipeline = None
        self.feature_cols = None
        
    def train(self, snow_cover_data: pd.DataFrame, test_size: float = 0.2):
        """
        Train snow-cover model on labeled snow hours.
        
        Args:
            snow_cover_data: DataFrame with snow-cover hours
            test_size: Fraction for test set
            
        Returns:
            Dictionary with performance metrics
        """
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error, r2_score
        
        # Feature candidates
        feature_candidates = [
            'temperature_2m', 'temperature_2m_spread', 'wind_speed_10m',
            'global_tilted_irradiance', 'shortwave_radiation',
            'direct_normal_irradiance', 'direct_radiation', 'diffuse_radiation',
            'cloud_cover', 'cloud_cover_low', 'cloud_cover_mid', 'cloud_cover_high',
            'pv_pred_clear'  # baseline
        ]
        
        # Use 'baseline' alias for consistency
        if 'pv_pred_clear' in snow_cover_data.columns:
            snow_cover_data = snow_cover_data.copy()
            snow_cover_data['baseline'] = snow_cover_data['pv_pred_clear']
            feature_candidates = [
                'baseline' if f == 'pv_pred_clear' else f
                for f in feature_candidates
            ]
        
        # Select available features
        self.feature_cols = [
            f for f in feature_candidates
            if f in snow_cover_data.columns
        ]
        
        if 'baseline' not in self.feature_cols:
            raise RuntimeError("'baseline' or 'pv_pred_clear' not found.")
        
        # Prepare data
        X = snow_cover_data[self.feature_cols].copy()
        y = snow_cover_data['pv_w'].copy()
        
        # Remove missing targets
        valid_mask = y.notna() & X.notna().any(axis=1)
        X = X[valid_mask]
        y = y[valid_mask]
        
        if len(X) < 20:
            raise RuntimeError("Too few valid samples for training.")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, shuffle=True
        )
        
        # Drop all-NaN columns
        all_nan_cols = X_train.columns[X_train.isna().all()]
        if len(all_nan_cols):
            X_train = X_train.drop(columns=all_nan_cols)
            X_test = X_test.drop(columns=[c for c in all_nan_cols if c in X_test.columns])
            self.feature_cols = [c for c in self.feature_cols if c not in set(all_nan_cols)]
        
        # Build pipeline
        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("model", HuberRegressor(alpha=0.0, epsilon=1.35, max_iter=5000))
        ])
        
        # Train
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.pipeline.predict(X_test)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred) if y_test.nunique() > 1 else np.nan
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict snow-cover PV power."""
        return self.pipeline.predict(X[self.feature_cols])
    
    def save(self, path: str):
        """Save model to disk."""
        joblib.dump(self.pipeline, path)
    
    def load(self, path: str):
        """Load model from disk."""
        self.pipeline = joblib.load(path)
        if hasattr(self.pipeline.named_steps['imputer'], 'feature_names_in_'):
            self.feature_cols = list(self.pipeline.named_steps['imputer'].feature_names_in_)
