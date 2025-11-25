"""Fine-tuned rule sets for fuzzy snow adhesion prediction.

This module contains optimized rule sets based on the benchmarking results
from the initial rule sets (A-E). These fine-tuned versions aim to improve:
- Balanced accuracy on complete vs none snow cover scenarios
- Reduced false positives (predicting snow when panels are clean)
- Better discrimination between light and heavy snow coverage

Fine-tuning strategies:
- Rule Set FT-A: Stricter thresholds (requires stronger evidence for snow)
- Rule Set FT-B: Enhanced temperature sensitivity
- Rule Set FT-C: Shortfall-dominant (focuses on power loss patterns)
- Rule Set FT-D: Conservative (minimizes false positives)
- Rule Set FT-E: Aggressive (maximizes true positives)
"""

from typing import List, Dict

# =====================================================================
# RULE SET FT-A: STRICTER THRESHOLDS
# =====================================================================
# Strategy: Require stronger evidence before predicting significant snow adhesion
# - Higher snowfall thresholds
# - More restrictive temperature windows
# - Combines multiple indicators

RULE_SET_FT_A: List[Dict] = [
    {
        'id': 'FT-A1',
        'name': 'Heavy recent snowfall with freezing temps',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('temp_2m', 'freezing'),
        ],
        'output': 'complete',
        'rationale': 'Heavy snow + freezing = maximum adhesion'
    },
    {
        'id': 'FT-A2',
        'name': 'Moderate snowfall with deep snow base and cold',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'cold'),
        ],
        'output': 'heavy',
        'rationale': 'Persistent cold + snow accumulation = strong adhesion'
    },
    {
        'id': 'FT-A3',
        'name': 'High shortfall with freezing and moderate snow depth',
        'conditions': [
            ('shortfall', 'high'),
            ('temp_2m', 'freezing'),
            ('snow_depth_today', 'moderate'),
        ],
        'output': 'heavy',
        'rationale': 'Power loss confirms significant snow cover'
    },
    {
        'id': 'FT-A4',
        'name': 'Moderate snowfall with near-zero temps and high irradiance',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'near0'),
            ('irradiance', 'high'),
        ],
        'output': 'moderate',
        'rationale': 'Melting conditions but still significant coverage'
    },
    {
        'id': 'FT-A5',
        'name': 'Light snowfall with very high shortfall',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('shortfall', 'very_high'),
            ('temp_2m', 'freezing'),
        ],
        'output': 'moderate',
        'rationale': 'Extreme power loss suggests more snow than expected'
    },
    {
        'id': 'FT-A6',
        'name': 'Minimal snow with warm temps and high irradiance',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'mild'),
            ('irradiance', 'high'),
        ],
        'output': 'light',
        'rationale': 'Quick melting conditions'
    },
    {
        'id': 'FT-A7',
        'name': 'Low shortfall with any snowfall',
        'conditions': [
            ('shortfall', 'low'),
        ],
        'output': 'light',
        'rationale': 'Low power loss = minimal snow impact'
    },
    {
        'id': 'FT-A8',
        'name': 'Negligible shortfall',
        'conditions': [
            ('shortfall', 'negligible'),
        ],
        'output': 'none',
        'rationale': 'No significant power loss = clean panels'
    },
    {
        'id': 'FT-A9',
        'name': 'Warm temperatures override',
        'conditions': [
            ('temp_2m', 'warm'),
        ],
        'output': 'none',
        'rationale': 'Too warm for snow to stick'
    },
    {
        'id': 'FT-A10',
        'name': 'No snowfall recorded',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'none'),
        ],
        'output': 'none',
        'rationale': 'No snow present'
    },
]

# =====================================================================
# RULE SET FT-B: ENHANCED TEMPERATURE SENSITIVITY
# =====================================================================
# Strategy: Temperature is the primary discriminator
# - Fine-grained temperature-based rules
# - Temperature spread for melt/refreeze cycles

RULE_SET_FT_B: List[Dict] = [
    {
        'id': 'FT-B1',
        'name': 'Freezing temps with any significant snowfall',
        'conditions': [
            ('temp_2m', 'freezing'),
            ('snowfall_2d', 'moderate'),
        ],
        'output': 'complete',
        'rationale': 'Freezing temps prevent melting'
    },
    {
        'id': 'FT-B2',
        'name': 'Near-zero temps with heavy snowfall',
        'conditions': [
            ('temp_2m', 'near0'),
            ('snowfall_2d', 'heavy'),
        ],
        'output': 'heavy',
        'rationale': 'Borderline melting with heavy snow'
    },
    {
        'id': 'FT-B3',
        'name': 'Cold temps with moderate snow',
        'conditions': [
            ('temp_2m', 'cold'),
            ('snowfall_2d', 'light'),
            ('snow_depth_today', 'moderate'),
        ],
        'output': 'moderate',
        'rationale': 'Cold enough to maintain coverage'
    },
    {
        'id': 'FT-B4',
        'name': 'Large temp spread indicates melt-refreeze',
        'conditions': [
            ('temp_spread', 'large'),
            ('snowfall_2d', 'moderate'),
        ],
        'output': 'moderate',
        'rationale': 'Temperature cycling creates persistent snow'
    },
    {
        'id': 'FT-B5',
        'name': 'Mild temps with recent snowfall',
        'conditions': [
            ('temp_2m', 'mild'),
            ('snowfall_2d', 'light'),
        ],
        'output': 'light',
        'rationale': 'Melting but some snow remains'
    },
    {
        'id': 'FT-B6',
        'name': 'Warm temps clear any snow',
        'conditions': [
            ('temp_2m', 'warm'),
        ],
        'output': 'none',
        'rationale': 'Too warm for snow persistence'
    },
    {
        'id': 'FT-B7',
        'name': 'Mild temps with no recent snowfall',
        'conditions': [
            ('temp_2m', 'mild'),
            ('snowfall_2d', 'none'),
        ],
        'output': 'none',
        'rationale': 'Old snow melted'
    },
    {
        'id': 'FT-B8',
        'name': 'Near-zero with high irradiance',
        'conditions': [
            ('temp_2m', 'near0'),
            ('irradiance', 'very_high'),
        ],
        'output': 'light',
        'rationale': 'Solar heating promotes melting'
    },
]

# =====================================================================
# RULE SET FT-C: SHORTFALL-DOMINANT
# =====================================================================
# Strategy: Power loss is the most reliable indicator
# - Primary focus on shortfall magnitude
# - Secondary meteorological confirmation

RULE_SET_FT_C: List[Dict] = [
    {
        'id': 'FT-C1',
        'name': 'Very high shortfall',
        'conditions': [
            ('shortfall', 'very_high'),
        ],
        'output': 'complete',
        'rationale': 'Extreme power loss = complete coverage'
    },
    {
        'id': 'FT-C2',
        'name': 'High shortfall with cold temps',
        'conditions': [
            ('shortfall', 'high'),
            ('temp_2m', 'freezing'),
        ],
        'output': 'complete',
        'rationale': 'High loss + cold confirms full coverage'
    },
    {
        'id': 'FT-C3',
        'name': 'High shortfall with moderate temps',
        'conditions': [
            ('shortfall', 'high'),
            ('temp_2m', 'near0'),
        ],
        'output': 'heavy',
        'rationale': 'Significant but potentially melting'
    },
    {
        'id': 'FT-C4',
        'name': 'Medium shortfall with snowfall',
        'conditions': [
            ('shortfall', 'medium'),
            ('snowfall_2d', 'moderate'),
        ],
        'output': 'moderate',
        'rationale': 'Moderate loss + snow = partial coverage'
    },
    {
        'id': 'FT-C5',
        'name': 'Medium shortfall without recent snowfall',
        'conditions': [
            ('shortfall', 'medium'),
            ('snowfall_2d', 'none'),
        ],
        'output': 'moderate',
        'rationale': 'Persistent old snow or debris'
    },
    {
        'id': 'FT-C6',
        'name': 'Low shortfall',
        'conditions': [
            ('shortfall', 'low'),
        ],
        'output': 'light',
        'rationale': 'Minor power impact'
    },
    {
        'id': 'FT-C7',
        'name': 'Negligible shortfall',
        'conditions': [
            ('shortfall', 'negligible'),
        ],
        'output': 'none',
        'rationale': 'No measurable impact'
    },
]

# =====================================================================
# RULE SET FT-D: CONSERVATIVE (Minimize False Positives)
# =====================================================================
# Strategy: Predict "none" unless strong evidence of snow
# - High thresholds for snow prediction
# - Multiple confirming indicators required

RULE_SET_FT_D: List[Dict] = [
    {
        'id': 'FT-D1',
        'name': 'Very high shortfall AND heavy snowfall AND freezing',
        'conditions': [
            ('shortfall', 'very_high'),
            ('snowfall_2d', 'heavy'),
            ('temp_2m', 'freezing'),
        ],
        'output': 'complete',
        'rationale': 'Triple confirmation of complete coverage'
    },
    {
        'id': 'FT-D2',
        'name': 'High shortfall AND moderate snowfall AND cold',
        'conditions': [
            ('shortfall', 'high'),
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'freezing'),
        ],
        'output': 'heavy',
        'rationale': 'Strong multi-indicator confirmation'
    },
    {
        'id': 'FT-D3',
        'name': 'Medium shortfall AND snowfall AND deep snow base',
        'conditions': [
            ('shortfall', 'medium'),
            ('snowfall_2d', 'light'),
            ('snow_depth_today', 'deep'),
        ],
        'output': 'moderate',
        'rationale': 'Multiple indicators of persistent snow'
    },
    {
        'id': 'FT-D4',
        'name': 'Low shortfall with snowfall',
        'conditions': [
            ('shortfall', 'low'),
            ('snowfall_2d', 'light'),
        ],
        'output': 'light',
        'rationale': 'Minimal confirmed impact'
    },
    {
        'id': 'FT-D5',
        'name': 'Default to clean unless proven otherwise',
        'conditions': [
            ('snowfall_2d', 'none'),
        ],
        'output': 'none',
        'rationale': 'Conservative default'
    },
    {
        'id': 'FT-D6',
        'name': 'Warm temps override any snow',
        'conditions': [
            ('temp_2m', 'warm'),
        ],
        'output': 'none',
        'rationale': 'Too warm for persistence'
    },
    {
        'id': 'FT-D7',
        'name': 'Negligible shortfall',
        'conditions': [
            ('shortfall', 'negligible'),
        ],
        'output': 'none',
        'rationale': 'No impact = no snow'
    },
]

# =====================================================================
# RULE SET FT-E: AGGRESSIVE (Maximize True Positives)
# =====================================================================
# Strategy: Predict snow coverage with lower thresholds
# - Sensitive to any snow indicators
# - Better at catching edge cases

RULE_SET_FT_E: List[Dict] = [
    {
        'id': 'FT-E1',
        'name': 'Any heavy snowfall',
        'conditions': [
            ('snowfall_2d', 'heavy'),
        ],
        'output': 'complete',
        'rationale': 'Heavy snow likely causes coverage'
    },
    {
        'id': 'FT-E2',
        'name': 'Moderate snowfall with any shortfall',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('shortfall', 'medium'),
        ],
        'output': 'heavy',
        'rationale': 'Likely significant coverage'
    },
    {
        'id': 'FT-E3',
        'name': 'Light snowfall with freezing temps',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'freezing'),
        ],
        'output': 'moderate',
        'rationale': 'Cold preserves even light snow'
    },
    {
        'id': 'FT-E4',
        'name': 'Deep snow base indicates coverage',
        'conditions': [
            ('snow_depth_today', 'deep'),
        ],
        'output': 'moderate',
        'rationale': 'Deep ground snow suggests panel coverage'
    },
    {
        'id': 'FT-E5',
        'name': 'Moderate snow depth with any snowfall',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('snowfall_2d', 'light'),
        ],
        'output': 'moderate',
        'rationale': 'Snow environment + new snow'
    },
    {
        'id': 'FT-E6',
        'name': 'High irradiance with cold temps and snow',
        'conditions': [
            ('irradiance', 'high'),
            ('temp_2m', 'cold'),
            ('snowfall_2d', 'light'),
        ],
        'output': 'light',
        'rationale': 'Some melting but snow present'
    },
    {
        'id': 'FT-E7',
        'name': 'Any shortfall above negligible',
        'conditions': [
            ('shortfall', 'low'),
        ],
        'output': 'light',
        'rationale': 'Any power loss suggests some coverage'
    },
    {
        'id': 'FT-E8',
        'name': 'Only warm temps clear snow',
        'conditions': [
            ('temp_2m', 'warm'),
            ('shortfall', 'negligible'),
        ],
        'output': 'none',
        'rationale': 'Strong evidence of no snow'
    },
]

# =====================================================================
# METADATA
# =====================================================================

RULE_SET_FINETUNED_METADATA = {
    'FT-A': {
        'name': 'Stricter Thresholds',
        'rule_count': len(RULE_SET_FT_A),
        'description': 'Requires stronger evidence before predicting significant snow adhesion',
        'features': ['snowfall_2d', 'temp_2m', 'shortfall', 'snow_depth_today', 'irradiance'],
        'characteristics': 'Balanced approach with higher thresholds for snow prediction'
    },
    'FT-B': {
        'name': 'Temperature-Focused',
        'rule_count': len(RULE_SET_FT_B),
        'description': 'Temperature-driven with fine-grained thermal discrimination',
        'features': ['temp_2m', 'temp_spread', 'snowfall_2d', 'snow_depth_today', 'irradiance'],
        'characteristics': 'Temperature as primary discriminator with melt/refreeze awareness'
    },
    'FT-C': {
        'name': 'Shortfall-Dominant',
        'rule_count': len(RULE_SET_FT_C),
        'description': 'Power loss as primary indicator with meteorological confirmation',
        'features': ['shortfall', 'temp_2m', 'snowfall_2d'],
        'characteristics': 'Relies on measured power loss as ground truth'
    },
    'FT-D': {
        'name': 'Conservative',
        'rule_count': len(RULE_SET_FT_D),
        'description': 'Minimizes false positives with multiple confirming indicators',
        'features': ['shortfall', 'snowfall_2d', 'temp_2m', 'snow_depth_today'],
        'characteristics': 'High precision, requires strong evidence for snow prediction'
    },
    'FT-E': {
        'name': 'Aggressive',
        'rule_count': len(RULE_SET_FT_E),
        'description': 'Maximizes true positives with sensitive thresholds',
        'features': ['snowfall_2d', 'temp_2m', 'shortfall', 'snow_depth_today', 'irradiance'],
        'characteristics': 'High recall, catches edge cases and light coverage'
    },
}

# =====================================================================
# HELPER FUNCTIONS
# =====================================================================

def get_finetuned_rule_set(set_id: str) -> List[Dict]:
    """Get a specific fine-tuned rule set by ID.
    
    Args:
        set_id: Rule set identifier ('FT-A', 'FT-B', 'FT-C', 'FT-D', 'FT-E')
        
    Returns:
        List of rule definitions
        
    Raises:
        ValueError: If set_id is not valid
    """
    rule_sets = {
        'FT-A': RULE_SET_FT_A,
        'FT-B': RULE_SET_FT_B,
        'FT-C': RULE_SET_FT_C,
        'FT-D': RULE_SET_FT_D,
        'FT-E': RULE_SET_FT_E,
    }
    
    if set_id not in rule_sets:
        raise ValueError(f"Invalid rule set ID: {set_id}. Must be one of: {list(rule_sets.keys())}")
    
    return rule_sets[set_id]


def get_finetuned_metadata(set_id: str) -> Dict:
    """Get metadata for a specific fine-tuned rule set.
    
    Args:
        set_id: Rule set identifier ('FT-A', 'FT-B', 'FT-C', 'FT-D', 'FT-E')
        
    Returns:
        Dictionary with metadata
        
    Raises:
        ValueError: If set_id is not valid
    """
    if set_id not in RULE_SET_FINETUNED_METADATA:
        raise ValueError(f"Invalid rule set ID: {set_id}. Must be one of: {list(RULE_SET_FINETUNED_METADATA.keys())}")
    
    return RULE_SET_FINETUNED_METADATA[set_id]


def list_all_finetuned_rule_sets() -> Dict:
    """List all available fine-tuned rule sets with their metadata.
    
    Returns:
        Dictionary mapping set_id to metadata
    """
    return RULE_SET_FINETUNED_METADATA.copy()


__all__ = [
    'RULE_SET_FT_A',
    'RULE_SET_FT_B',
    'RULE_SET_FT_C',
    'RULE_SET_FT_D',
    'RULE_SET_FT_E',
    'RULE_SET_FINETUNED_METADATA',
    'get_finetuned_rule_set',
    'get_finetuned_metadata',
    'list_all_finetuned_rule_sets',
]
