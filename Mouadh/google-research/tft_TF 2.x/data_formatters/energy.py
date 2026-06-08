# coding=utf-8
"""Custom formatting functions for Energy Forecasting dataset.

Defines dataset specific column definitions and data transformations for
electrical load forecasting with weather, sentiment, and other features.
"""

import data_formatters.base
import libs.utils as utils
import pandas as pd
import numpy as np
import sklearn.preprocessing
from datetime import datetime

GenericDataFormatter = data_formatters.base.GenericDataFormatter
DataTypes = data_formatters.base.DataTypes
InputTypes = data_formatters.base.InputTypes


class CustomLabelEncoder(sklearn.preprocessing.LabelEncoder):
    """Label encoder that handles unseen labels by assigning them to a default 'unknown' category."""

    def __init__(self):
        super().__init__()
        self.unknown_label = -1

    def fit(self, y):
        """Fit label encoder and add unknown category."""
        super().fit(y)
        # Add an unknown category
        self.classes_ = np.append(self.classes_, ['__UNKNOWN__'])
        return self

    def transform(self, y):
        """Transform labels, mapping unseen labels to unknown category."""
        y = np.array(y)
        transformed = np.zeros(len(y), dtype=int)

        for i, label in enumerate(y):
            if label in self.classes_[:-1]:  # Exclude the __UNKNOWN__ category
                transformed[i] = np.where(self.classes_[:-1] == label)[0][0]
            else:
                # Map unseen labels to the unknown category (last index)
                transformed[i] = len(self.classes_) - 1

        return transformed


class EnergyFormatter(GenericDataFormatter):
    """Defines and formats data for the energy forecasting dataset.

    This formatter handles electrical load forecasting with multiple input types:
    - Weather data (temperature averages)
    - News sentiment features
    - Calendar features (time-based)
    - Content analysis features
    - Embedding features
    - Topic modeling features
    - Frequency analysis features

    Attributes:
        column_definition: Defines input and data type of column used in the experiment.
        identifiers: Entity identifiers used in experiments (if any).
    """

    _column_definition = [
    # Core identifiers and time
    ('datetime', DataTypes.DATE, InputTypes.TIME),
    ('id', DataTypes.CATEGORICAL, InputTypes.ID),  # Original time identifier
    
    # Target variable
    ('Actual Total Load [MW] - BZN|IE(SEM)', DataTypes.REAL_VALUED, InputTypes.TARGET),


    ('entity_type', DataTypes.CATEGORICAL, InputTypes.STATIC_INPUT),
    
    # Known future inputs (temporal features that can be forecasted)
    ('year_x', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('month_x', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('day', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('hour', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('minute', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('day_of_week_x', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('day_of_year', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('week_of_year', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('quarter', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('is_weekend', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('day_name_x', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('month_name', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('time_of_day', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    ('is_holiday', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    
    # Cyclical encodings (known)
    ('hour_sin', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('hour_cos', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('day_of_week_sin', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('day_of_week_cos', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('month_sin', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('month_cos', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('day_of_year_sin', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('day_of_year_cos', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('minute_sin', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    ('minute_cos', DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT),
    
    # Historical load features (observed)
    ('load_avg', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_lag_1h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_lag_24h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_lag_168h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_rolling_mean_24h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_rolling_std_24h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_rolling_min_24h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('actual_load_rolling_max_24h', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    
    # Weather features (observed)
    ('temperature', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('humidity', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('wind_speed', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('precipitation', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    
    # Holiday information
    ('holiday_name', DataTypes.CATEGORICAL, InputTypes.KNOWN_INPUT),
    
    
    
    # News article counts (observed)
    ('Total_Articles', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('High_Confidence_Articles', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('article_count', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    
    
     # Title Frequency features (observed)
    ('title_freq_abuse', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_arrested', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_award', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_case', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_check', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_christmas', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_coronavirus', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_covid', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_dead', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_dy', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_festival', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_flight', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_guilty', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_headline', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_inquiry', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_jailed', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_newspaper', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_picture', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_protest', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_reality', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_sale', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_sport', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_stabbing', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_travel', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_vaccine', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_war', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_winter', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('title_freq_world', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),

    # Sentiment / other features
    ('Average_Polarity', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('Positive %', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('Negative %', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),

    # Embedding features
    ('emb_dim_3', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_6', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_7', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_8', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_12', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_14', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_17', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_18', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_21', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_22', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_24', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_27', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_32', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_34', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_35', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_37', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_39', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_44', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_48', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_50', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_51', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_53', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_56', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_57', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_58', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_59', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_60', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_61', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_63', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_64', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_65', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_68', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_69', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_70', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_71', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_74', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_75', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_76', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_77', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_78', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_79', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_86', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_87', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_90', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_91', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_96', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
    ('emb_dim_97', DataTypes.REAL_VALUED, InputTypes.OBSERVED_INPUT),
]

    def __init__(self):
        """Initialises formatter."""
        self.identifiers = ['energy_system']  # Single entity for this dataset
        self._real_scalers = None
        self._cat_scalers = None
        self._target_scaler = None
        self._num_classes_per_cat_input = None

    def split_data(self, df, valid_boundary_date='2019-06-01', test_boundary_date='2020-06-01'):
        """Splits data frame into training-validation-test data frames.

        Args:
            df: Source data frame to split.
            valid_boundary_date: Starting date for validation data
            test_boundary_date: Starting date for test data

        Returns:
            Tuple of transformed (train, valid, test) data.
        """
        print('Formatting train-valid-test splits.')

        # Convert datetime column to datetime if it's not already
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)

        # Add ID column if not present (required by TFT)
        if 'id' not in df.columns:
            df['id'] = 'energy_system'  # Single entity identifier

        # Add static entity type column if not present
        if 'entity_type' not in df.columns:
            df['entity_type'] = 'energy_grid'  # Static identifier for this entity type

        # Remove unwanted columns
        columns_to_remove = ['Unnamed: 0', 'forecast_MW']
        for col in columns_to_remove:
            if col in df.columns:
                df = df.drop(col, axis=1)
                print(f"Removed column: {col}")

        # Filter columns to only those defined in column_definition
        defined_cols = [col[0] for col in self._column_definition]
        available_cols = [col for col in defined_cols if col in df.columns]
        missing_cols = [col for col in defined_cols if col not in df.columns]

        if missing_cols:
            print(f"Warning: Missing columns: {missing_cols}")
            # Create dummy columns for missing features (filled with 0)
            for col in missing_cols:
                if col not in ['id', 'entity_type']:  # We already added these above
                    df[col] = 0
                    print(f"Created dummy column '{col}' filled with 0")

        # Select only the columns we need
        df = df[defined_cols].copy()

        # Create splits based on dates
        valid_boundary = pd.to_datetime(valid_boundary_date)
        test_boundary = pd.to_datetime(test_boundary_date)

        train = df[df['datetime'] < valid_boundary].copy()
        valid = df[(df['datetime'] >= valid_boundary) &
                  (df['datetime'] < test_boundary)].copy()
        test = df[df['datetime'] >= test_boundary].copy()

        print(f"Train: {len(train)} samples ({train['datetime'].min()} to {train['datetime'].max()})")
        print(f"Valid: {len(valid)} samples ({valid['datetime'].min()} to {valid['datetime'].max()})")
        print(f"Test: {len(test)} samples ({test['datetime'].min()} to {test['datetime'].max()})")

        # Set scalers on training data
        self.set_scalers(train)

        # Transform all splits
        train_transformed = self.transform_inputs(train)
        valid_transformed = self.transform_inputs(valid)
        test_transformed = self.transform_inputs(test)

        return train_transformed, valid_transformed, test_transformed

    def set_scalers(self, df):
        """Calibrates scalers using the data supplied.

        Args:
            df: Data to use to calibrate scalers.
        """
        print('Setting scalers with training data...')

        column_definitions = self.get_column_definition()
        target_column = utils.get_single_col_by_input_type(InputTypes.TARGET, column_definitions)

        # Get real-valued columns (excluding ID and TIME)
        real_inputs = utils.extract_cols_from_data_type(
            DataTypes.REAL_VALUED, column_definitions,
            {InputTypes.ID, InputTypes.TIME})

        # Fit scalers for real-valued inputs
        if real_inputs:
            real_data = df[real_inputs].fillna(0)  # Fill missing values
            self._real_scalers = sklearn.preprocessing.StandardScaler().fit(real_data.values)

        # Target scaler (for inverse transform of predictions)
        target_data = df[[target_column]].fillna(df[target_column].mean())
        self._target_scaler = sklearn.preprocessing.StandardScaler().fit(target_data.values)

        # Get categorical columns
        categorical_inputs = utils.extract_cols_from_data_type(
            DataTypes.CATEGORICAL, column_definitions,
            {InputTypes.ID, InputTypes.TIME})

        # Fit categorical scalers with better handling of unseen labels
        categorical_scalers = {}
        num_classes = []
        for col in categorical_inputs:
            # Handle missing values and convert to string
            srs = df[col].fillna('missing').apply(str)

            # Create a custom label encoder that handles unseen labels
            encoder = CustomLabelEncoder()
            encoder.fit(srs.values)
            categorical_scalers[col] = encoder
            num_classes.append(len(encoder.classes_))

        self._cat_scalers = categorical_scalers
        self._num_classes_per_cat_input = num_classes

    def transform_inputs(self, df):
        """Performs feature transformations.

        Args:
            df: Data frame to transform.

        Returns:
            Transformed data frame.
        """
        if self._real_scalers is None and self._cat_scalers is None:
            raise ValueError('Scalers have not been set!')

        output = df.copy()

        column_definitions = self.get_column_definition()

        # Transform real-valued inputs
        real_inputs = utils.extract_cols_from_data_type(
            DataTypes.REAL_VALUED, column_definitions,
            {InputTypes.ID, InputTypes.TIME})

        if real_inputs and self._real_scalers is not None:
            # Fill missing values before scaling
            real_data = output[real_inputs].fillna(0)
            output[real_inputs] = self._real_scalers.transform(real_data.values)

        # Transform categorical inputs
        categorical_inputs = utils.extract_cols_from_data_type(
            DataTypes.CATEGORICAL, column_definitions,
            {InputTypes.ID, InputTypes.TIME})

        for col in categorical_inputs:
            # Handle missing values and convert to string
            string_df = output[col].fillna('missing').apply(str)
            output[col] = self._cat_scalers[col].transform(string_df)

        return output

    def format_predictions(self, predictions):
        """Reverts any normalisation to give predictions in original scale.

        Args:
            predictions: Dataframe of model predictions.

        Returns:
            Data frame of unnormalised predictions.
        """
        output = predictions.copy()

        column_names = predictions.columns

        for col in column_names:
            if col not in {'forecast_time', 'identifier'}:
                # Reshape for inverse transform
                pred_values = predictions[col].values.reshape(-1, 1)
                output[col] = self._target_scaler.inverse_transform(pred_values).flatten()

        return output

    def get_fixed_params(self):
        """Returns fixed model parameters for experiments."""

        # Simply return the basic parameters like other formatters
        # The TFT framework will generate the detailed input mappings internally
        fixed_params = {
            'total_time_steps': 7 * 24,  # 7 days of data (hourly)
            'num_encoder_steps': 5 * 24,  # 5 days for encoding (history)
            'num_epochs': 50,
            'early_stopping_patience': 10,
            'multiprocessing_workers': 4,
        }

        return fixed_params

    def get_default_model_params(self):
        """Returns default optimised model parameters."""

        model_params = {
            'dropout_rate': 0.2,
            'hidden_layer_size': 64,
            'learning_rate': 0.001,
            'minibatch_size': 16,
            'max_gradient_norm': 1.0,
            'num_heads': 4,
            'stack_size': 1
        }

        return model_params

    def get_num_samples_for_calibration(self):
        """Gets the default number of training and validation samples.

        Returns:
            Tuple of (training samples, validation samples)
        """
        return None, None  # Use subset for faster training during development
