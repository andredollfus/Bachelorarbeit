"""
Fuzzy inference system for snow adhesion on PV panels.

This system predicts the snow adhesion coefficient (0-1):
  0 = clean panels (no snow sticking)
  1 = fully covered panels (complete snow adhesion)
"""
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import warnings
import joblib
from . import rule_sets

warnings.filterwarnings('ignore')


class FuzzySnowInference:
    """
    Fuzzy Mamdani inference system for snow adhesion on PV panels.
    
    Predicts how much snow sticks to panels (adhesion coefficient 0-1),
    NOT whether it will snow (we get that from weather forecast).
    """
    
    def __init__(self, rule_set_id='A'):
        """
        Initialize fuzzy snow inference system.
        
        Parameters
        ----------
        rule_set_id : str, default='A'
            Rule set identifier to use:
            - 'A': Baseline (current 23 rules)
            - 'B': Simplified (17 rules, no shortfall-only/t_spread)
            - 'C': Physics-Only (12 rules, pure meteorology)
            - 'D': Hybrid (12 rules, weather-only, shortfall removed)
            - 'E': Data-Driven (13 rules, best from explain_df)
        """
        self.snow_ctrl = None
        self.snow_inference = None
        self.rules = []
        self.rule_metadata = []  # Store rule names and structure for explainability
        self.rule_set_id = rule_set_id
        self._setup_system(rule_set_id)
        
    def _setup_system(self, rule_set_id='A'):
        """
        Initialize fuzzy system with membership functions and rules.
        
        Parameters
        ----------
        rule_set_id : str
            Which rule set to load ('A', 'B', 'C', 'D', or 'E')
        """
        # =====================================================================
        # INPUT VARIABLES (antecedents)
        # =====================================================================
        
        # 1) Snowfall (mm in last 2 days) - forecast-tuned
        snowfall = ctrl.Antecedent(np.arange(0, 10, 0.1), 'snowfall_2d')
        snowfall['none'] = fuzz.trimf(snowfall.universe, [0, 0, 0.1])
        snowfall['light'] = fuzz.trimf(snowfall.universe, [0.05, 0.4, 1.0])
        snowfall['moderate'] = fuzz.trimf(snowfall.universe, [0.8, 1.8, 3.2])
        snowfall['heavy'] = fuzz.trapmf(snowfall.universe, [2.5, 4.0, 10, 10])
        
        # 2) Temperature (C) - forecast-tuned
        temp = ctrl.Antecedent(np.arange(-15, 20, 0.5), 'temp_2m')
        temp['freezing'] = fuzz.trapmf(temp.universe, [-15, -15, -3, 1])
        temp['near0'] = fuzz.trimf(temp.universe, [-3, 0, 3])
        temp['cold'] = fuzz.trimf(temp.universe, [0, 3, 6])
        temp['mild'] = fuzz.trimf(temp.universe, [4, 8, 12])
        temp['warm'] = fuzz.trapmf(temp.universe, [10, 13, 20, 20])
        
        # 3) Shortfall (W)
        shortfall = ctrl.Antecedent(np.arange(0, 350000, 1000), 'shortfall')
        shortfall['negligible'] = fuzz.trimf(shortfall.universe, [0, 0, 30000])
        shortfall['low'] = fuzz.trimf(shortfall.universe, [20000, 60000, 100000])
        shortfall['medium'] = fuzz.trimf(shortfall.universe, [80000, 140000, 200000])
        shortfall['high'] = fuzz.trimf(shortfall.universe, [180000, 250000, 300000])
        shortfall['very_high'] = fuzz.trapmf(shortfall.universe, [280000, 320000, 350000, 350000])
        
        # 4) Snow depth (meters) - forecast-tuned
        snow_depth = ctrl.Antecedent(np.arange(0, 2, 0.01), 'snow_depth_today')
        snow_depth['none'] = fuzz.trimf(snow_depth.universe, [0, 0, 0.01])
        snow_depth['thin'] = fuzz.trimf(snow_depth.universe, [0.005, 0.03, 0.08])
        snow_depth['moderate'] = fuzz.trimf(snow_depth.universe, [0.05, 0.15, 0.30])
        snow_depth['deep'] = fuzz.trapmf(snow_depth.universe, [0.25, 0.40, 2, 2])

        # 4b) Snow depth increase (meters/day)
        snow_depth_inc = ctrl.Antecedent(np.arange(0, 0.30, 0.005), 'snow_depth_increase')
        snow_depth_inc['none'] = fuzz.trimf(snow_depth_inc.universe, [0, 0, 0.005])
        snow_depth_inc['small'] = fuzz.trimf(snow_depth_inc.universe, [0.003, 0.015, 0.035])
        snow_depth_inc['medium'] = fuzz.trimf(snow_depth_inc.universe, [0.03, 0.06, 0.10])
        snow_depth_inc['large'] = fuzz.trapmf(snow_depth_inc.universe, [0.08, 0.12, 0.30, 0.30])
        
        # 5) Irradiance (W/m2) - forecast-tuned
        irradiance = ctrl.Antecedent(np.arange(0, 1500, 10), 'irradiance')
        irradiance['very_low'] = fuzz.trapmf(irradiance.universe, [0, 0, 30, 120])
        irradiance['low'] = fuzz.trimf(irradiance.universe, [80, 200, 350])
        irradiance['medium'] = fuzz.trimf(irradiance.universe, [250, 450, 650])
        irradiance['high'] = fuzz.trimf(irradiance.universe, [550, 800, 1000])
        irradiance['very_high'] = fuzz.trapmf(irradiance.universe, [900, 1100, 1500, 1500])
        
        # 6) Cloud cover (%)
        cloud = ctrl.Antecedent(np.arange(0, 101, 1), 'cloud_cover')
        cloud['clear'] = fuzz.trapmf(cloud.universe, [0, 0, 10, 25])
        cloud['partly'] = fuzz.trimf(cloud.universe, [15, 40, 65])
        cloud['mostly'] = fuzz.trimf(cloud.universe, [55, 75, 90])
        cloud['overcast'] = fuzz.trapmf(cloud.universe, [85, 95, 100, 100])
        
        # 7) Wind speed (m/s) - forecast-tuned
        wind = ctrl.Antecedent(np.arange(0, 25, 0.5), 'wind_speed')
        wind['calm'] = fuzz.trapmf(wind.universe, [0, 0, 1.5, 4])
        wind['light'] = fuzz.trimf(wind.universe, [3, 5, 7])
        wind['moderate'] = fuzz.trimf(wind.universe, [6, 9, 12])
        wind['strong'] = fuzz.trapmf(wind.universe, [11, 16, 25, 25])
        
        # 8) Temperature spread (°C) - for fog/inversion detection
        t_spread = ctrl.Antecedent(np.arange(0, 15, 0.5), 'temp_spread')
        t_spread['small'] = fuzz.trimf(t_spread.universe, [0, 0, 3])
        t_spread['medium'] = fuzz.trimf(t_spread.universe, [2, 5, 8])
        t_spread['large'] = fuzz.trapmf(t_spread.universe, [7, 10, 15, 15])
        
        # =====================================================================
        # OUTPUT VARIABLE (consequent): Snow Adhesion Coefficient
        # =====================================================================
        # 0.0 = no snow sticking (clean panels, full output)
        # 1.0 = complete snow adhesion (fully covered, minimal output)
        snow_adhesion = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'snow_adhesion')
        snow_adhesion['none'] = fuzz.trimf(snow_adhesion.universe, [0, 0, 0.15])         # Clean panels
        snow_adhesion['light'] = fuzz.trimf(snow_adhesion.universe, [0.05, 0.25, 0.45])  # Slight coverage
        snow_adhesion['moderate'] = fuzz.trimf(snow_adhesion.universe, [0.35, 0.55, 0.75])  # Partial coverage
        snow_adhesion['heavy'] = fuzz.trimf(snow_adhesion.universe, [0.65, 0.85, 0.95])  # Strong coverage
        snow_adhesion['complete'] = fuzz.trimf(snow_adhesion.universe, [0.90, 1.0, 1.0]) # Fully blocked
        
        # =====================================================================
        # EXPERT RULES - Dynamic Rule Loading
        # =====================================================================
        
        # Load rules based on selected rule set
        rule_definitions = rule_sets.get_rule_set(rule_set_id)
        
        # Build fuzzy rules dynamically
        rules_list = []
        self.rule_metadata = []
        
        for rule_def in rule_definitions:
            # Build antecedent (conditions)
            antecedent_expr = None
            for var_name, term_name in rule_def['conditions']:
                # Map variable names to actual fuzzy variable objects
                if var_name == 'snowfall_2d':
                    var = snowfall
                elif var_name == 'temp_2m':
                    var = temp
                elif var_name == 'shortfall':
                    var = shortfall
                elif var_name == 'snow_depth_today':
                    var = snow_depth
                elif var_name == 'snow_depth_increase':
                    var = snow_depth_inc
                elif var_name == 'irradiance':
                    var = irradiance
                elif var_name == 'cloud_cover':
                    var = cloud
                elif var_name == 'wind_speed':
                    var = wind
                elif var_name == 'temp_spread':
                    var = t_spread
                else:
                    raise ValueError(f"Unknown variable name: {var_name}")
                
                # Combine conditions with AND
                if antecedent_expr is None:
                    antecedent_expr = var[term_name]
                else:
                    antecedent_expr = antecedent_expr & var[term_name]
            
            # Build consequent (output)
            output_term = rule_def['output']
            consequent_expr = snow_adhesion[output_term]
            
            # Create rule
            rule = ctrl.Rule(antecedent_expr, consequent_expr)
            rules_list.append(rule)
            
            # Store metadata
            self.rule_metadata.append({
                "name": f"{rule_def['id']}: {rule_def['name']}",
                "antecedent": rule_def['conditions'],
                "consequent": ("snow_adhesion", output_term),
                "rationale": rule_def['rationale']
            })
        
        self.rules = rules_list
        
        # Create control system
        self.snow_ctrl = ctrl.ControlSystem(self.rules)
        self.snow_inference = ctrl.ControlSystemSimulation(self.snow_ctrl)
        
        # Store variable objects for membership computation
        self.antecedents = {
            'snowfall_2d': snowfall,
            'temp_2m': temp,
            'shortfall': shortfall,
            'snow_depth_today': snow_depth,
            'snow_depth_increase': snow_depth_inc,
            'irradiance': irradiance,
            'cloud_cover': cloud,
            'wind_speed': wind,
            'temp_spread': t_spread,
        }
        self.consequent = snow_adhesion
    
    def _compute_memberships(self, **inputs):
        """
        Compute membership grades for all input variables.
        
        Args:
            **inputs: Keyword arguments with input values
            
        Returns:
            dict: Nested dictionary {var_name: {label: membership_value}}
        """
        memberships = {}
        for var_name, x in inputs.items():
            if var_name not in self.antecedents:
                continue
            var_obj = self.antecedents[var_name]
            memberships[var_name] = {}
            for label in var_obj.terms:
                # Compute membership using fuzz.interp_membership
                mu = fuzz.interp_membership(var_obj.universe, var_obj[label].mf, x)
                memberships[var_name][label] = float(mu)
        return memberships
    
    def _compute_rule_activations(self, memberships):
        """
        Compute activation strength for each rule.
        
        Args:
            memberships: Dictionary of membership values from _compute_memberships
            
        Returns:
            list: List of rule activation dictionaries
        """
        rule_logs = []
        for i, metadata in enumerate(self.rule_metadata):
            # Compute activation (AND = min of all antecedent memberships)
            mus = []
            antecedent_mfs = []
            for var, label in metadata["antecedent"]:
                mu = memberships.get(var, {}).get(label, 0.0)
                mus.append(mu)
                antecedent_mfs.append({
                    "var": var,
                    "label": label,
                    "mu": float(mu),
                })
            activation = min(mus) if mus else 0.0
            
            rule_logs.append({
                "rule_num": i + 1,
                "name": metadata["name"],
                "activation": float(activation),
                "antecedent_mfs": antecedent_mfs,
                "consequent_var": metadata["consequent"][0],
                "consequent_label": metadata["consequent"][1],
            })
        return rule_logs
    
    def _aggregate_output(self, rule_logs):
        """
        Aggregate output fuzzy sets based on rule activations.
        
        Args:
            rule_logs: List of rule activation dictionaries
            
        Returns:
            dict: Aggregated output information
        """
        # For each output label, take the maximum activation across all rules
        output_aggregation = {}
        for rule in rule_logs:
            label = rule["consequent_label"]
            activation = rule["activation"]
            if label not in output_aggregation:
                output_aggregation[label] = activation
            else:
                output_aggregation[label] = max(output_aggregation[label], activation)
        
        return {
            "aggregation_method": "max",
            "output_memberships": output_aggregation,
        }
    
    def _defuzzify(self, aggregated_output):
        """
        Defuzzify aggregated output to crisp value.
        Note: This is a simplified version. The actual skfuzzy defuzzification
        is more complex, but this gives us the general approach.
        
        Args:
            aggregated_output: Dictionary from _aggregate_output
            
        Returns:
            float: Crisp output value
        """
        # Use centroid defuzzification (simplified)
        output_mfs = aggregated_output["output_memberships"]
        
        # Define centroids for each output label
        centroids = {
            "none": 0.075,
            "light": 0.25,
            "moderate": 0.55,
            "heavy": 0.85,
            "complete": 0.95,
        }
        
        # Weighted average by activation
        numerator = sum(centroids.get(label, 0.5) * activation 
                       for label, activation in output_mfs.items())
        denominator = sum(output_mfs.values())
        
        if denominator > 0:
            return numerator / denominator
        else:
            return 0.1  # Default fallback
    
    def infer_with_explanation(self, **inputs):
        """
        Perform fuzzy inference with detailed explanation of the reasoning process.
        
        Args:
            **inputs: Input variables (snowfall_2d, temp_2m, shortfall, etc.)
            
        Returns:
            tuple: (crisp_output, explanation_dict)
                crisp_output: float - Snow adhesion coefficient (0-1)
                explanation_dict: dict with keys:
                    - inputs: Input values used
                    - memberships: Membership values for each variable
                    - rules: Rule activations with details
                    - aggregated_output: Aggregated fuzzy output
                    - crisp_output: Final defuzzified value
        """
        # Clip inputs to valid ranges
        clipped_inputs = {}
        for k, v in inputs.items():
            if k == 'snowfall_2d':
                clipped_inputs[k] = float(np.clip(v, 0, 9.9))
            elif k == 'temp_2m':
                clipped_inputs[k] = float(np.clip(v, -14.9, 19.9))
            elif k == 'shortfall':
                clipped_inputs[k] = float(np.clip(max(0, v), 0, 349000))
            elif k == 'snow_depth_today':
                clipped_inputs[k] = float(np.clip(v, 0, 1.99))
            elif k == 'snow_depth_increase':
                clipped_inputs[k] = float(np.clip(max(0, v), 0, 0.29))
            elif k == 'irradiance':
                clipped_inputs[k] = float(np.clip(v, 0, 1499))
            elif k == 'cloud_cover':
                clipped_inputs[k] = float(np.clip(v, 0, 100))
            elif k == 'wind_speed':
                clipped_inputs[k] = float(np.clip(v, 0, 24.9))
            elif k == 'temp_spread':
                clipped_inputs[k] = float(np.clip(v, 0, 14.9))
            else:
                clipped_inputs[k] = float(v)
        
        # 1) Compute memberships
        memberships = self._compute_memberships(**clipped_inputs)
        
        # 2) Compute rule activations
        rule_logs = self._compute_rule_activations(memberships)
        
        # 3) Aggregate output
        aggregated_output = self._aggregate_output(rule_logs)
        
        # 4) Defuzzify (we'll also use the real system for comparison)
        try:
            sim = self._new_sim()
            for k, v in clipped_inputs.items():
                sim.input[k] = v
            sim.compute()
            crisp = float(sim.output['snow_adhesion'])
        except Exception:
            # Fallback to manual defuzzification
            crisp = self._defuzzify(aggregated_output)
        
        # 5) Build explanation object
        explanation = {
            "inputs": clipped_inputs,
            "memberships": memberships,
            "rules": rule_logs,
            "aggregated_output": aggregated_output,
            "crisp_output": float(crisp),
        }
        
        return float(crisp), explanation
    
    def _new_sim(self):
        """Create fresh simulation to avoid state leakage between rows."""
        return ctrl.ControlSystemSimulation(self.snow_ctrl)
    
    def _clip_inputs(self, row: pd.Series) -> dict:
        """
        Clip all input values to valid ranges.
        
        Args:
            row: Series with required features
            
        Returns:
            dict: Clipped input values
        """
        return dict(
            snowfall_2d=float(np.clip(row['snowfall_2d'], 0, 9.9)),
            temp_2m=float(np.clip(row['temp_2m'], -14.9, 19.9)),
            shortfall=float(np.clip(max(0, row.get('shortfall', 0)), 0, 349000)),
            snow_depth_today=float(np.clip(row['snow_depth_today'], 0, 1.99)),
            snow_depth_increase=float(np.clip(max(0, row.get('snow_depth_increase', 0)), 0, 0.29)),
            irradiance=float(np.clip(row['irradiance'], 0, 1499)),
            cloud_cover=float(np.clip(row['cloud_cover'], 0, 100)),
            wind_speed=float(np.clip(row['wind_speed'], 0, 24.9)),
            temp_spread=float(np.clip(row['temp_spread'], 0, 14.9)),
        )
    
    def compute_adhesion(self, row: pd.Series) -> float:
        """
        Compute fuzzy snow adhesion coefficient for a single hour.
        
        Args:
            row: Series with required features:
                - snowfall_2d: cumulative snowfall last 2 days (mm)
                - temp_2m: 2m temperature (C)
                - shortfall: power shortfall (W)
                - snow_depth_today: snow depth on ground (m)
                - snow_depth_increase: day-over-day snow depth increase (m)
                - irradiance: total solar irradiance (W/m2)
                - cloud_cover: cloud cover percentage (%)
                - wind_speed: wind speed (m/s)
                - temp_spread: temperature spread (C)
        
        Returns:
            float: Snow adhesion coefficient (0=clean, 1=fully covered)
        """
        vals = self._clip_inputs(row)
        try:
            # Create fresh simulation to avoid state leakage
            sim = self._new_sim()
            
            # Set inputs
            for k, v in vals.items():
                sim.input[k] = v
            
            # Compute
            sim.compute()
            return float(sim.output['snow_adhesion'])
        except Exception:
            # Fallback: use weather-based heuristic (shortfall not available for forecasts)
            if vals.get('snowfall_2d', 0) > 2 and vals.get('temp_2m', 10) < 0:
                return 0.7  # Cold + heavy snow = likely adhesion
            elif vals.get('snowfall_2d', 0) > 0 and vals.get('temp_2m', 10) < 2:
                return 0.4  # Some snow + cold = moderate adhesion
            else:
                return 0.1  # Default: minimal adhesion
    
    def predict(self, df: pd.DataFrame) -> pd.Series:
        """
        Predict snow adhesion coefficients for all rows.
        
        Args:
            df: DataFrame with required features
            
        Returns:
            Series of snow adhesion coefficients (0=clean, 1=fully covered)
        """
        adhesion = df.apply(self.compute_adhesion, axis=1)
        return adhesion.fillna(0.1)  # Default to slight adhesion if computation fails
    
    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute snow adhesion for multiple samples.
        
        Args:
            df: DataFrame with required input columns
            
        Returns:
            Array of snow adhesion coefficients (0=clean, 1=fully covered)
        """
        results = np.zeros(len(df))
        for i, (_, row) in enumerate(df.iterrows()):
            results[i] = self.compute_adhesion(row)
        return results
    
    def create_hybrid_predictions(
        self,
        snow_df: pd.DataFrame,
        threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Create hybrid predictions using fuzzy adhesion coefficient.
        
        Args:
            snow_df: DataFrame with predictions from both models
            threshold: Decision threshold for snow adhesion
            
        Returns:
            DataFrame with hybrid predictions weighted by adhesion
        """
        df = snow_df.copy()
        
        # Binary decision: use snow model if adhesion > threshold
        df['use_snow_model'] = (df['fuzzy_snow_adhesion'] > threshold).astype(int)
        
        # Hybrid prediction
        df['pv_pred_hybrid'] = np.where(
            df['use_snow_model'] == 1,
            df['pv_pred_snow'],
            df['pv_pred_clear']
        )
        
        # Fallback to clear-sky if missing
        df['pv_pred_hybrid'] = df['pv_pred_hybrid'].fillna(df['pv_pred_clear'])
        
        return df
    
    def save(self, path: str, threshold: float = 0.5):
        """Save fuzzy system to disk."""
        joblib.dump({
            'control_system': self.snow_ctrl,
            'simulation': self.snow_inference,
            'threshold': threshold,
            'rules_count': len(self.rules)
        }, path)
    
    @classmethod
    def load(cls, path: str):
        """Load fuzzy system from disk."""
        data = joblib.load(path)
        system = cls()
        system.snow_ctrl = data['control_system']
        system.snow_inference = data['simulation']
        return system, data.get('threshold', 0.5)
    
    def get_rule_set_info(self):
        """
        Get information about the current rule set.
        
        Returns
        -------
        dict
            Metadata about the active rule set including name, description,
            rule count, features used, and characteristics
        """
        return rule_sets.get_metadata(self.rule_set_id)
    
    @staticmethod
    def list_available_rule_sets():
        """
        List all available rule sets for benchmarking.
        
        Returns
        -------
        dict
            Dictionary mapping rule set IDs to their metadata
        """
        return rule_sets.list_all_rule_sets()


# For backward compatibility
SnowCoverFuzzySystem = FuzzySnowInference
