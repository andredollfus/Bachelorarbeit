"""
Rule Set Definitions for Fuzzy Snow Adhesion Benchmarking
==========================================================

This module defines different fuzzy rule configurations for systematic
rule-base optimization and benchmarking.

Rule Sets:
- Set A: Baseline (Current 23 rules without R4, R8, R9, R18, R26)
- Set B: Simplified (17 rules, removes shortfall/t_spread/cloud-only rules)
- Set C: Physics-Only (12 rules, pure meteorological features)
- Set D: Hybrid (12 rules, weather-only, stronger snowfall/depth cues)
- Set E: Data-Driven (13 rules, best performing rules from explain_df)
- Set FT-A through FT-E: Fine-tuned variants (imported from rule_sets_finetuned)
"""

import numpy as np

# Import fine-tuned rule sets
try:
    from .rule_sets_finetuned import (
        RULE_SET_FT_A, RULE_SET_FT_B, RULE_SET_FT_C, 
        RULE_SET_FT_D, RULE_SET_FT_E,
        get_finetuned_metadata
    )
    FINETUNED_AVAILABLE = True
except ImportError:
    FINETUNED_AVAILABLE = False
    RULE_SET_FT_A = RULE_SET_FT_B = RULE_SET_FT_C = RULE_SET_FT_D = RULE_SET_FT_E = None


# =============================================================================
# RULE SET A: BASELINE (Current Implementation - 23 Rules)
# =============================================================================
# This is your current rule base after deleting R4, R8, R9, R18, R26

RULE_SET_A = [
    {
        'id': 'R1',
        'name': 'Heavy snowfall with freezing temps and calm wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('temp_2m', 'freezing'),
            ('wind_speed', 'calm')
        ],
        'output': 'complete',
        'rationale': 'Optimal conditions for maximum snow adhesion'
    },
    {
        'id': 'R2',
        'name': 'Deep snow cover with freezing temps and very low irradiance',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'freezing'),
            ('irradiance', 'very_low')
        ],
        'output': 'complete',
        'rationale': 'Thick snow layer persists without melting'
    },
    {
        'id': 'R3',
        'name': 'Deep snow with cold temps and calm wind',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'calm')
        ],
        'output': 'heavy',
        'rationale': 'Significant snow coverage maintained in cold conditions'
    },
    {
        'id': 'R5',
        'name': 'High shortfall with cold temps',
        'conditions': [
            ('shortfall', 'high'),
            ('temp_2m', 'cold')
        ],
        'output': 'heavy',
        'rationale': 'Snow causes significant power loss in cold temps'
    },
    {
        'id': 'R6',
        'name': 'Moderate snow and freezing temp',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'freezing')
        ],
        'output': 'heavy',
        'rationale': 'Fresh moderate snowfall sticks at freezing temps'
    },
    {
        'id': 'R7',
        'name': 'Moderate snow depth with near-zero temp and low irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'near0'),
            ('irradiance', 'low')
        ],
        'output': 'heavy',
        'rationale': 'Moderate snow persists with minimal melting'
    },
    {
        'id': 'R10',
        'name': 'Light snowfall with cold temps and calm wind',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'calm')
        ],
        'output': 'moderate',
        'rationale': 'Light snow accumulates in calm cold conditions'
    },
    {
        'id': 'R11',
        'name': 'Moderate snow depth with freezing temp and medium irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'freezing'),
            ('irradiance', 'medium')
        ],
        'output': 'moderate',
        'rationale': 'Some melting occurs but snow remains'
    },
    {
        'id': 'R12',
        'name': 'Heavy snowfall with strong wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('wind_speed', 'strong')
        ],
        'output': 'moderate',
        'rationale': 'Wind removes snow from panels'
    },
    {
        'id': 'R13',
        'name': 'Medium shortfall with cold temps',
        'conditions': [
            ('shortfall', 'medium'),
            ('temp_2m', 'cold')
        ],
        'output': 'moderate',
        'rationale': 'Moderate power loss from partial snow coverage'
    },
    {
        'id': 'R14',
        'name': 'Thin snow with freezing temp and overcast skies',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'freezing'),
            ('cloud_cover', 'overcast')
        ],
        'output': 'light',
        'rationale': 'Minimal snow in cold conditions with low solar heating - downgraded to light'
    },
    {
        'id': 'R15',
        'name': 'Near-zero temp with high irradiance and moderate wind',
        'conditions': [
            ('temp_2m', 'near0'),
            ('irradiance', 'high'),
            ('wind_speed', 'moderate')
        ],
        'output': 'light',
        'rationale': 'Melting and wind removal reduce adhesion - downgraded to light'
    },
    {
        'id': 'R16',
        'name': 'Thin snow with cold temp and strong wind',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Wind removes most snow despite cold temps'
    },
    {
        'id': 'R17',
        'name': 'Light snowfall with near-zero temp and medium irradiance',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'near0'),
            ('irradiance', 'medium')
        ],
        'output': 'light',
        'rationale': 'Light snow partially melts at near-zero temps'
    },
    {
        'id': 'R19',
        'name': 'Moderate snow depth with near-zero temp and high irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'near0'),
            ('irradiance', 'high')
        ],
        'output': 'light',
        'rationale': 'Strong melting reduces coverage'
    },
    {
        'id': 'R20',
        'name': 'Warm temp with no snow depth',
        'conditions': [
            ('temp_2m', 'warm'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'No snow present and warm conditions prevent accumulation'
    },
    {
        'id': 'R21',
        'name': 'Mild temp with high irradiance',
        'conditions': [
            ('temp_2m', 'mild'),
            ('irradiance', 'high')
        ],
        'output': 'none',
        'rationale': 'All snow melts - downgraded to none'
    },
    {
        'id': 'R22',
        'name': 'No snowfall and no snow depth',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'No snow present'
    },
    {
        'id': 'R23',
        'name': 'Low shortfall with mild temp',
        'conditions': [
            ('shortfall', 'low'),
            ('temp_2m', 'mild')
        ],
        'output': 'light',
        'rationale': 'Minimal power loss with melting conditions - downgraded to light'
    },
    {
        'id': 'R24',
        'name': 'Negligible shortfall with warm temp',
        'conditions': [
            ('shortfall', 'negligible'),
            ('temp_2m', 'warm')
        ],
        'output': 'none',
        'rationale': 'Nearly no power loss and no snow accumulation possible - downgraded to none'
    },
    {
        'id': 'R25',
        'name': 'No snowfall with thin snow depth and strong wind',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'thin'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Minimal residual snow blown away'
    },
    {
        'id': 'R27',
        'name': 'High temp spread with mild temp',
        'conditions': [
            ('temp_spread', 'large'),
            ('temp_2m', 'mild')
        ],
        'output': 'light',
        'rationale': 'Variable temps with melting - downgraded to light'
    },
    {
        'id': 'R28',
        'name': 'Thin snow with near-zero temp and high irradiance',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'near0'),
            ('irradiance', 'high')
        ],
        'output': 'light',
        'rationale': 'Minimal snow melts completely - downgraded to light'
    },
]


# =============================================================================
# RULE SET B: SIMPLIFIED (17 Rules)
# =============================================================================
# Removes shortfall-only, t_spread, and cloud/irradiance-only rules

RULE_SET_B = [
    # COMPLETE ADHESION
    {
        'id': 'R1-B',
        'name': 'Heavy snowfall with freezing temps and calm wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('temp_2m', 'freezing'),
            ('wind_speed', 'calm')
        ],
        'output': 'complete',
        'rationale': 'Optimal conditions for maximum snow adhesion'
    },
    {
        'id': 'R2-B',
        'name': 'Deep snow with freezing temp and very low irradiance',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'freezing'),
            ('irradiance', 'very_low')
        ],
        'output': 'complete',
        'rationale': 'Thick snow layer persists without melting'
    },
    # HEAVY ADHESION
    {
        'id': 'R3-B',
        'name': 'Deep snow with cold temps and calm wind',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'calm')
        ],
        'output': 'heavy',
        'rationale': 'Significant snow coverage maintained'
    },
    {
        'id': 'R4-B',
        'name': 'Moderate snowfall with freezing temp and overcast',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'freezing'),
            ('cloud_cover', 'overcast')
        ],
        'output': 'heavy',
        'rationale': 'Fresh moderate snowfall sticks in cold cloudy conditions'
    },
    {
        'id': 'R5-B',
        'name': 'Near-zero temp with moderate snow and low irradiance',
        'conditions': [
            ('temp_2m', 'near0'),
            ('snow_depth_today', 'moderate'),
            ('irradiance', 'low')
        ],
        'output': 'heavy',
        'rationale': 'Snow persists with minimal melting'
    },
    # MODERATE ADHESION
    {
        'id': 'R6-B',
        'name': 'Light snowfall with cold temps and calm wind',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'calm')
        ],
        'output': 'moderate',
        'rationale': 'Light snow accumulates in calm conditions'
    },
    {
        'id': 'R7-B',
        'name': 'Moderate snow with freezing temp and medium irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'freezing'),
            ('irradiance', 'medium')
        ],
        'output': 'moderate',
        'rationale': 'Some melting but snow remains'
    },
    {
        'id': 'R8-B',
        'name': 'Heavy snowfall with strong wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('wind_speed', 'strong')
        ],
        'output': 'moderate',
        'rationale': 'Wind removes significant snow from panels'
    },
    {
        'id': 'R9-B',
        'name': 'Thin snow with freezing temp and overcast',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'freezing'),
            ('cloud_cover', 'overcast')
        ],
        'output': 'moderate',
        'rationale': 'Minimal snow in cold cloudy conditions'
    },
    # LIGHT ADHESION
    {
        'id': 'R10-B',
        'name': 'Near-zero temp with high irradiance and moderate wind',
        'conditions': [
            ('temp_2m', 'near0'),
            ('irradiance', 'high'),
            ('wind_speed', 'moderate')
        ],
        'output': 'light',
        'rationale': 'Melting and wind reduce adhesion'
    },
    {
        'id': 'R11-B',
        'name': 'Thin snow with cold temp and strong wind',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Wind removes most snow'
    },
    {
        'id': 'R12-B',
        'name': 'Light snowfall with near-zero temp and medium irradiance',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'near0'),
            ('irradiance', 'medium')
        ],
        'output': 'light',
        'rationale': 'Light snow partially melts'
    },
    {
        'id': 'R13-B',
        'name': 'Moderate snow with near-zero temp and high irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'near0'),
            ('irradiance', 'high')
        ],
        'output': 'light',
        'rationale': 'Strong melting reduces coverage'
    },
    # NO ADHESION
    {
        'id': 'R14-B',
        'name': 'Warm temp with no snow',
        'conditions': [
            ('temp_2m', 'warm'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'No snow present'
    },
    {
        'id': 'R15-B',
        'name': 'Mild temp with high irradiance',
        'conditions': [
            ('temp_2m', 'mild'),
            ('irradiance', 'high')
        ],
        'output': 'none',
        'rationale': 'All snow melts'
    },
    {
        'id': 'R16-B',
        'name': 'No snowfall and no snow depth',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'No snow present'
    },
    {
        'id': 'R17-B',
        'name': 'Strong wind with cold temp and high irradiance',
        'conditions': [
            ('wind_speed', 'strong'),
            ('temp_2m', 'cold'),
            ('irradiance', 'high')
        ],
        'output': 'none',
        'rationale': 'Wind removes snow even in cold conditions'
    },
]


# =============================================================================
# RULE SET C: PHYSICS-ONLY (12 Rules)
# =============================================================================
# Pure meteorological features: snowfall, snow_depth, temp, wind, irradiance

RULE_SET_C = [
    # COMPLETE
    {
        'id': 'R1-C',
        'name': 'Heavy snowfall with freezing temp and calm wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('temp_2m', 'freezing'),
            ('wind_speed', 'calm')
        ],
        'output': 'complete',
        'rationale': 'Physics: Maximum snow accumulation in ideal conditions'
    },
    {
        'id': 'R2-C',
        'name': 'Deep snow with freezing temp',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'freezing')
        ],
        'output': 'complete',
        'rationale': 'Physics: Thick snow layer maintained at freezing'
    },
    # HEAVY
    {
        'id': 'R3-C',
        'name': 'Deep snow with cold temp',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'cold')
        ],
        'output': 'heavy',
        'rationale': 'Physics: Significant snow coverage in cold'
    },
    {
        'id': 'R4-C',
        'name': 'Moderate snowfall with freezing temp',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'freezing')
        ],
        'output': 'heavy',
        'rationale': 'Physics: Fresh moderate snowfall sticks'
    },
    {
        'id': 'R5-C',
        'name': 'Moderate snow with near-zero temp and low irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'near0'),
            ('irradiance', 'low')
        ],
        'output': 'heavy',
        'rationale': 'Physics: Minimal melting preserves snow'
    },
    # MODERATE
    {
        'id': 'R6-C',
        'name': 'Light snowfall with cold temp',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'cold')
        ],
        'output': 'moderate',
        'rationale': 'Physics: Light accumulation in cold'
    },
    {
        'id': 'R7-C',
        'name': 'Moderate snow with freezing temp',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'freezing')
        ],
        'output': 'moderate',
        'rationale': 'Physics: Moderate snow maintained'
    },
    {
        'id': 'R8-C',
        'name': 'Heavy snowfall with strong wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('wind_speed', 'strong')
        ],
        'output': 'moderate',
        'rationale': 'Physics: Wind removes deposited snow'
    },
    # LIGHT
    {
        'id': 'R9-C',
        'name': 'Near-zero temp with high irradiance and thin snow',
        'conditions': [
            ('temp_2m', 'near0'),
            ('irradiance', 'high'),
            ('snow_depth_today', 'thin')
        ],
        'output': 'light',
        'rationale': 'Physics: Solar melting of minimal snow'
    },
    {
        'id': 'R10-C',
        'name': 'Thin snow with strong wind',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Physics: Wind removes minimal snow'
    },
    # NONE
    {
        'id': 'R11-C',
        'name': 'Warm temp with no snow',
        'conditions': [
            ('temp_2m', 'warm'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'Physics: No snow possible in warmth'
    },
    {
        'id': 'R12-C',
        'name': 'No snowfall and no snow depth',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'Physics: No snow present'
    },
]


# =============================================================================
# RULE SET D: HYBRID (12 Rules)
# =============================================================================
# Weather-only hybrid with stronger snowfall and snow-depth cues

RULE_SET_D = [
    # COMPLETE
    {
        'id': 'R1-D',
        'name': 'Heavy snowfall with freezing temp and calm wind',
        'conditions': [
            ('snowfall_2d', 'heavy'),
            ('temp_2m', 'freezing'),
            ('wind_speed', 'calm')
        ],
        'output': 'complete',
        'rationale': 'Physics: Optimal snow conditions'
    },
    {
        'id': 'R2-D',
        'name': 'Deep snow with freezing temp and very low irradiance',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'freezing'),
            ('irradiance', 'very_low')
        ],
        'output': 'complete',
        'rationale': 'Physics: Thick snow persists without melting'
    },
    # HEAVY
    {
        'id': 'R3-D',
        'name': 'Deep snow with cold temp',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'cold')
        ],
        'output': 'heavy',
        'rationale': 'Physics: Deep snow maintained in cold'
    },
    {
        'id': 'R4-D',
        'name': 'Moderate snowfall with freezing temp',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'freezing')
        ],
        'output': 'heavy',
        'rationale': 'Physics: Fresh snow sticks at freezing'
    },
    {
        'id': 'R5-D',
        'name': 'Rapid snow depth increase with freezing temp',
        'conditions': [
            ('snow_depth_increase', 'large'),
            ('temp_2m', 'freezing')
        ],
        'output': 'heavy',
        'rationale': 'Forecast cue: fast accumulation in freezing temps'
    },
    {
        'id': 'R6-D',
        'name': 'Moderate snowfall with existing snow depth',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('snow_depth_today', 'moderate')
        ],
        'output': 'heavy',
        'rationale': 'Forecast cue: fresh snow on existing cover'
    },
    # MODERATE
    {
        'id': 'R7-D',
        'name': 'Snow depth increase with near-zero temp',
        'conditions': [
            ('snow_depth_increase', 'medium'),
            ('temp_2m', 'near0')
        ],
        'output': 'moderate',
        'rationale': 'Forecast cue: accumulation around freezing'
    },
    {
        'id': 'R8-D',
        'name': 'Light snowfall with cold temp',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'cold')
        ],
        'output': 'moderate',
        'rationale': 'Physics: Light snow in cold conditions'
    },
    {
        'id': 'R9-D',
        'name': 'Thin snow with freezing temp',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'freezing')
        ],
        'output': 'moderate',
        'rationale': 'Physics: Minimal snow maintained at freezing'
    },
    # LIGHT
    {
        'id': 'R10-D',
        'name': 'Thin snow with strong wind',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Physics: Wind removes minimal snow'
    },
    # NONE
    {
        'id': 'R11-D',
        'name': 'No snow depth and no snowfall',
        'conditions': [
            ('snow_depth_today', 'none'),
            ('snowfall_2d', 'none')
        ],
        'output': 'none',
        'rationale': 'Physics: No snow present'
    },
    {
        'id': 'R12-D',
        'name': 'Mild temp with high irradiance',
        'conditions': [
            ('temp_2m', 'mild'),
            ('irradiance', 'high')
        ],
        'output': 'none',
        'rationale': 'Physics: All snow melts'
    },
]


# =============================================================================
# RULE SET E: DATA-DRIVEN (13 Rules)
# =============================================================================
# Best performing rules from explain_df analysis

RULE_SET_E = [
    # COMPLETE
    {
        'id': 'R1-E',
        'name': 'Deep snow with freezing temp and very low irradiance',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'freezing'),
            ('irradiance', 'very_low')
        ],
        'output': 'complete',
        'rationale': 'Data: R2 showed strong consistent activation'
    },
    # HEAVY
    {
        'id': 'R2-E',
        'name': 'Deep snow with cold temp and calm wind',
        'conditions': [
            ('snow_depth_today', 'deep'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'calm')
        ],
        'output': 'heavy',
        'rationale': 'Data: R5 strong performance'
    },
    {
        'id': 'R3-E',
        'name': 'Moderate snowfall with freezing temp',
        'conditions': [
            ('snowfall_2d', 'moderate'),
            ('temp_2m', 'freezing')
        ],
        'output': 'heavy',
        'rationale': 'Data: R6 reliable in dataset'
    },
    {
        'id': 'R4-E',
        'name': 'Moderate snow with near-zero temp and low irradiance',
        'conditions': [
            ('snow_depth_today', 'moderate'),
            ('temp_2m', 'near0'),
            ('irradiance', 'low')
        ],
        'output': 'heavy',
        'rationale': 'Data: R7 performed strongly'
    },
    # MODERATE
    {
        'id': 'R5-E',
        'name': 'Medium shortfall with cold temp',
        'conditions': [
            ('shortfall', 'medium'),
            ('temp_2m', 'cold')
        ],
        'output': 'moderate',
        'rationale': 'Data: R13 worked perfectly'
    },
    {
        'id': 'R6-E',
        'name': 'Light snowfall with cold temp and calm wind',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'cold'),
            ('wind_speed', 'calm')
        ],
        'output': 'moderate',
        'rationale': 'Data: Balanced moderate coverage'
    },
    # LIGHT
    {
        'id': 'R7-E',
        'name': 'Thin snow with freezing temp and overcast',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('temp_2m', 'freezing'),
            ('cloud_cover', 'overcast')
        ],
        'output': 'light',
        'rationale': 'Data: R14 behavior confirmed'
    },
    {
        'id': 'R8-E',
        'name': 'Thin snow with strong wind',
        'conditions': [
            ('snow_depth_today', 'thin'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Data: R16 reliable'
    },
    {
        'id': 'R9-E',
        'name': 'Light snowfall with near-zero temp and medium irradiance',
        'conditions': [
            ('snowfall_2d', 'light'),
            ('temp_2m', 'near0'),
            ('irradiance', 'medium')
        ],
        'output': 'light',
        'rationale': 'Data: R17 consistent'
    },
    {
        'id': 'R10-E',
        'name': 'No snowfall with thin snow and strong wind',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'thin'),
            ('wind_speed', 'strong')
        ],
        'output': 'light',
        'rationale': 'Data: R27 performed well'
    },
    # NONE
    {
        'id': 'R11-E',
        'name': 'Warm temp with no snow',
        'conditions': [
            ('temp_2m', 'warm'),
            ('snow_depth_today', 'none')
        ],
        'output': 'none',
        'rationale': 'Data: R20 highly reliable'
    },
    {
        'id': 'R12-E',
        'name': 'No snowfall, no snow, negligible shortfall',
        'conditions': [
            ('snowfall_2d', 'none'),
            ('snow_depth_today', 'none'),
            ('shortfall', 'negligible')
        ],
        'output': 'none',
        'rationale': 'Data: R22 strong signal'
    },
    {
        'id': 'R13-E',
        'name': 'Negligible shortfall with warm temp',
        'conditions': [
            ('shortfall', 'negligible'),
            ('temp_2m', 'warm')
        ],
        'output': 'none',
        'rationale': 'Data: R25 avoided ghost activations'
    },
]


# =============================================================================
# METADATA
# =============================================================================

RULE_SET_METADATA = {
    'A': {
        'name': 'Baseline (Current)',
        'description': 'Current implementation with 23 rules (original 28 minus R4, R8, R9, R18, R26)',
        'rule_count': 23,
        'features': ['snowfall_2d', 'temp_2m', 'shortfall', 'snow_depth_today', 
                     'irradiance', 'cloud_cover', 'wind_speed', 'temp_spread'],
        'characteristics': 'Full feature set, includes all variable types'
    },
    'B': {
        'name': 'Simplified',
        'description': 'Removes shortfall-only, t_spread, and cloud/irradiance-only rules',
        'rule_count': 17,
        'features': ['snowfall_2d', 'temp_2m', 'snow_depth_today', 
                     'irradiance', 'cloud_cover', 'wind_speed'],
        'characteristics': 'Cleaner rule base, removes unstable features'
    },
    'C': {
        'name': 'Physics-Only',
        'description': 'Pure meteorological features, no ML-derived signals',
        'rule_count': 12,
        'features': ['snowfall_2d', 'temp_2m', 'snow_depth_today', 
                     'irradiance', 'wind_speed'],
        'characteristics': 'Most interpretable, hard physics only'
    },
    'D': {
        'name': 'Hybrid (No Shortfall)',
        'description': 'Weather-only hybrid rules tuned for forecast mode',
        'rule_count': 12,
        'features': ['snowfall_2d', 'temp_2m', 'snow_depth_today',
                     'snow_depth_increase', 'irradiance', 'wind_speed'],
        'characteristics': 'Forecast-robust, emphasizes snowfall and depth change'
    },
    'E': {
        'name': 'Data-Driven',
        'description': 'Best performing rules from explain_df analysis',
        'rule_count': 13,
        'features': ['snowfall_2d', 'temp_2m', 'shortfall', 'snow_depth_today', 
                     'irradiance', 'cloud_cover', 'wind_speed'],
        'characteristics': 'Empirically validated, avoids ghost activations'
    }
}


def get_rule_set(set_id):
    """
    Get a specific rule set by ID.
    
    Parameters
    ----------
    set_id : str
        Rule set identifier ('A', 'B', 'C', 'D', or 'E')
    
    Returns
    -------
    list
        List of rule dictionaries
    """
    rule_sets = {
        'A': RULE_SET_A,
        'B': RULE_SET_B,
        'C': RULE_SET_C,
        'D': RULE_SET_D,
        'E': RULE_SET_E
    }
    
    # Add fine-tuned rule sets if available
    if FINETUNED_AVAILABLE:
        rule_sets.update({
            'FT-A': RULE_SET_FT_A,
            'FT-B': RULE_SET_FT_B,
            'FT-C': RULE_SET_FT_C,
            'FT-D': RULE_SET_FT_D,
            'FT-E': RULE_SET_FT_E
        })
    
    if set_id not in rule_sets:
        available = list(rule_sets.keys())
        raise ValueError(f"Unknown rule set ID: {set_id}. Must be one of {available}")
    
    return rule_sets[set_id]


def get_metadata(set_id):
    """
    Get metadata for a specific rule set.
    
    Parameters
    ----------
    set_id : str
        Rule set identifier ('A', 'B', 'C', 'D', 'E', or 'FT-A' through 'FT-E')
    
    Returns
    -------
    dict
        Metadata dictionary
    """
    # Check baseline metadata first
    if set_id in RULE_SET_METADATA:
        return RULE_SET_METADATA[set_id]
    
    # Check fine-tuned metadata
    if FINETUNED_AVAILABLE and set_id.startswith('FT-'):
        ft_metadata = get_finetuned_metadata()
        if set_id in ft_metadata:
            return ft_metadata[set_id]
    
    available = list(RULE_SET_METADATA.keys())
    if FINETUNED_AVAILABLE:
        available.extend(['FT-A', 'FT-B', 'FT-C', 'FT-D', 'FT-E'])
    raise ValueError(f"Unknown rule set ID: {set_id}. Available: {available}")


def list_all_rule_sets():
    """
    List all available rule sets with their metadata.
    
    Returns
    -------
    dict
        Dictionary mapping set_id to metadata
    """
    all_metadata = RULE_SET_METADATA.copy()
    
    # Add fine-tuned metadata if available
    if FINETUNED_AVAILABLE:
        all_metadata.update(get_finetuned_metadata())
    
    return all_metadata
