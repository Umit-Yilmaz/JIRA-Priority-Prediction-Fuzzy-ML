"""
Feature Engineering Module
Handles all common feature transformations for both experiments
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder
import yaml
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def encode_priority(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode PRIORITY as ordinal: Trivial=0, Minor=1, Major=2, Critical=3, Blocker=4
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with encoded PRIORITY
    """
    config = load_config()
    priority_map = config['priority_encoding']
    
    df['PRIORITY_ENCODED'] = df['PRIORITY'].map(priority_map)
    
    logger.info("✓ PRIORITY encoded ordinally")
    logger.info(f"  Distribution: {df['PRIORITY_ENCODED'].value_counts().sort_index().to_dict()}")
    
    return df


def extract_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features from CREATED date column
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with date features added
    """
    logger.info("Extracting date features from CREATED column")
    
    # Convert to datetime if not already
    df['CREATED'] = pd.to_datetime(df['CREATED'])
    
    # Extract features
    df['created_hour'] = df['CREATED'].dt.hour
    df['created_day_of_week'] = df['CREATED'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['created_month'] = df['CREATED'].dt.month
    
    # Is weekend (Saturday=5, Sunday=6)
    df['is_weekend'] = (df['created_day_of_week'] >= 5).astype(int)
    
    # Is business hours (9 AM - 5 PM)
    df['is_business_hours'] = ((df['created_hour'] >= 9) & (df['created_hour'] < 17)).astype(int)
    
    logger.info("✓ Extracted 5 date features: hour, day_of_week, month, is_weekend, is_business_hours")
    
    return df


def encode_urgency_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create missing flags and encode URGENCY and IMPACT ordinally
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with encoded URGENCY and IMPACT
    """
    config = load_config()
    encoding_map = config['urgency_impact_encoding']
    
    # Create missing flags
    df['has_urgency'] = df['URGENCY'].notna().astype(int)
    df['has_impact'] = df['IMPACT'].notna().astype(int)
    
    logger.info(f"✓ Missing URGENCY: {(~df['URGENCY'].notna()).sum():,} rows")
    logger.info(f"✓ Missing IMPACT: {(~df['IMPACT'].notna()).sum():,} rows")
    
    # Fill missing with 'Unknown' and encode
    df['URGENCY'] = df['URGENCY'].fillna('Unknown')
    df['IMPACT'] = df['IMPACT'].fillna('Unknown')
    
    df['URGENCY_ENCODED'] = df['URGENCY'].map(encoding_map)
    df['IMPACT_ENCODED'] = df['IMPACT'].map(encoding_map)
    
    # Handle any unmapped values
    df['URGENCY_ENCODED'] = df['URGENCY_ENCODED'].fillna(0).astype(int)
    df['IMPACT_ENCODED'] = df['IMPACT_ENCODED'].fillna(0).astype(int)
    
    logger.info("✓ URGENCY and IMPACT encoded ordinally with missing flags")
    
    return df


def one_hot_encode_nominal(df: pd.DataFrame, train_idx: np.ndarray) -> tuple:
    """
    One-Hot Encode nominal features with frequency threshold for high cardinality
    
    Args:
        df: Input DataFrame
        train_idx: Training set indices (to fit encoder)
        
    Returns:
        Tuple of (encoded_df, encoder, encoded_columns)
    """
    config = load_config()
    nominal_features = config['one_hot_encoding']['nominal_features']
    high_card_threshold = config['one_hot_encoding']['high_cardinality_threshold']
    min_frequency = config['one_hot_encoding']['min_frequency']
    
    logger.info("One-Hot Encoding nominal features")
    
    # Process each nominal feature
    processed_dfs = []
    encoded_columns = []
    
    for feature in nominal_features:
        if feature not in df.columns:
            logger.warning(f"  ⚠ Feature '{feature}' not found in DataFrame, skipping")
            continue
        
        # Fill missing with 'Unknown'
        df[feature] = df[feature].fillna('Unknown').astype(str)
        
        # Check cardinality
        unique_count = df[feature].nunique()
        logger.info(f"  • {feature}: {unique_count} unique values")
        
        if unique_count > high_card_threshold:
            # Apply frequency threshold
            value_counts = df.loc[train_idx, feature].value_counts()
            rare_categories = value_counts[value_counts < min_frequency].index.tolist()
            
            if rare_categories:
                df[feature] = df[feature].apply(
                    lambda x: 'Other' if x in rare_categories else x
                )
                logger.info(f"    → Grouped {len(rare_categories)} rare categories into 'Other'")
        
        # One-Hot Encode
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        
        # Fit on training data only
        encoder.fit(df.loc[train_idx, [feature]])
        
        # Transform all data
        encoded_array = encoder.transform(df[[feature]])
        encoded_feature_names = [f"{feature}_{cat}" for cat in encoder.categories_[0]]
        
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=encoded_feature_names,
            index=df.index
        )
        
        processed_dfs.append(encoded_df)
        encoded_columns.extend(encoded_feature_names)
        
        logger.info(f"    → Created {len(encoded_feature_names)} OHE features")
    
    # Concatenate all encoded features
    if processed_dfs:
        ohe_df = pd.concat(processed_dfs, axis=1)
        logger.info(f"✓ Total OHE features: {len(encoded_columns)}")
        return ohe_df, encoded_columns
    else:
        return pd.DataFrame(index=df.index), []


def process_numerical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process numerical features (keep as-is)
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with numerical features
    """
    numerical_features = ['COMMENT_COUNT', 'COMMENTOR_COUNT']
    
    for feature in numerical_features:
        if feature in df.columns:
            df[feature] = df[feature].fillna(0).astype(int)
        else:
            logger.warning(f"  ⚠ Numerical feature '{feature}' not found, setting to 0")
            df[feature] = 0
    
    logger.info(f"✓ Processed {len(numerical_features)} numerical features")
    
    return df


def create_base_features(df: pd.DataFrame, train_idx: np.ndarray) -> tuple:
    """
    Create all base features common to both experiments
    
    Args:
        df: Input DataFrame
        train_idx: Training set indices
        
    Returns:
        Tuple of (features_df, feature_columns, target)
    """
    logger.info("\n" + "="*60)
    logger.info("Creating base feature set")
    logger.info("="*60 + "\n")
    
    # 1. Encode priority (target)
    df = encode_priority(df)
    
    # 2. Extract date features
    df = extract_date_features(df)
    
    # 3. Encode URGENCY and IMPACT
    df = encode_urgency_impact(df)
    
    # 4. One-Hot Encode nominal features
    ohe_df, ohe_columns = one_hot_encode_nominal(df, train_idx)
    
    # 5. Process numerical features
    df = process_numerical_features(df)
    
    # Combine all structured features
    structured_features = [
        'URGENCY_ENCODED', 'IMPACT_ENCODED',
        'has_urgency', 'has_impact',
        'created_hour', 'created_day_of_week', 'created_month',
        'is_weekend', 'is_business_hours',
        'COMMENT_COUNT', 'COMMENTOR_COUNT'
    ]
    
    # Create final feature DataFrame
    features_df = pd.concat([
        df[structured_features],
        ohe_df
    ], axis=1)
    
    feature_columns = structured_features + ohe_columns
    target = df['PRIORITY_ENCODED']
    
    logger.info(f"\n✓ Base features created:")
    logger.info(f"  • Structured features: {len(structured_features)}")
    logger.info(f"  • OHE features: {len(ohe_columns)}")
    logger.info(f"  • Total features: {len(feature_columns)}")
    
    return features_df, feature_columns, target, df


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Feature Engineering Pipeline")
    logger.info("="*60 + "\n")
    
    # Load configuration
    config = load_config()
    processed_dir = Path(__file__).parent.parent / config['data']['processed_dir']
    splits_dir = Path(__file__).parent.parent / config['data']['splits_dir']
    
    # Load filtered data
    logger.info("Loading filtered data...")
    df = pd.read_pickle(processed_dir / 'raw_filtered.pkl')
    
    # Load split indices
    logger.info("Loading split indices...")
    with open(splits_dir / 'train_idx.pkl', 'rb') as f:
        train_idx = pickle.load(f)
    
    # Create base features
    features_df, feature_columns, target, df_full = create_base_features(df, train_idx)
    
    # Save base features and metadata
    base_data = {
        'features': features_df,
        'target': target,
        'feature_columns': feature_columns,
        'text_columns': df_full[['SUMMARY', 'DESCRIPTION', 'PRIORITY']],  # Keep for text processing
        'metadata': df_full[['CREATED', 'PRIORITY']]
    }
    
    with open(processed_dir / 'base.pkl', 'wb') as f:
        pickle.dump(base_data, f)
    
    logger.info(f"\n✓ Base features saved to {processed_dir / 'base.pkl'}")
    logger.info("\n✅ Feature engineering complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
