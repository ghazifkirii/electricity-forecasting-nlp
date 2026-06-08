# coding=utf-8
# Copyright 2025 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generic helper functions used across codebase - TensorFlow 2.x version."""

import os
import pathlib

import numpy as np
import tensorflow as tf


# Generic.
def get_single_col_by_input_type(input_type, column_definition):
  """Returns name of single column.

  Args:
    input_type: Input type of column to extract
    column_definition: Column definition list for experiment
  """

  l = [tup[0] for tup in column_definition if tup[2] == input_type]

  if len(l) != 1:
    raise ValueError('Invalid number of columns for {}'.format(input_type))

  return l[0]


def extract_cols_from_data_type(data_type, column_definition,
                                excluded_input_types):
  """Extracts the names of columns that correspond to a define data_type.

  Args:
    data_type: DataType of columns to extract.
    column_definition: Column definition to use.
    excluded_input_types: Set of input types to exclude

  Returns:
    List of names for columns with data type specified.
  """
  return [
      tup[0]
      for tup in column_definition
      if tup[1] == data_type and tup[2] not in excluded_input_types
  ]


# Loss functions.
def tensorflow_quantile_loss(y, y_pred, quantile):
  """Computes quantile loss for tensorflow.

  Standard quantile loss as defined in the "Training Procedure" section of
  the main TFT paper

  Args:
    y: Targets
    y_pred: Predictions
    quantile: Quantile to use for loss calculations (between 0 & 1)

  Returns:
    Tensor for quantile loss.
  """

  # Checks quantile
  if quantile < 0 or quantile > 1:
    raise ValueError(
        'Illegal quantile value={}! Values should be between 0 and 1.'.format(
            quantile))

  prediction_underflow = y - y_pred
  q_loss = quantile * tf.maximum(prediction_underflow, 0.) + (
      1. - quantile) * tf.maximum(-prediction_underflow, 0.)

  return tf.reduce_sum(q_loss, axis=-1)


def numpy_normalised_quantile_loss(y, y_pred, quantile):
  """Computes normalised quantile loss for numpy arrays.

  Uses the q-Risk metric as defined in the "Training Procedure" section of the
  main TFT paper.

  Args:
    y: Targets
    y_pred: Predictions
    quantile: Quantile to use for loss calculations (between 0 & 1)

  Returns:
    Float for normalised quantile loss.
  """
  prediction_underflow = y - y_pred
  weighted_errors = quantile * np.maximum(prediction_underflow, 0.) \
      + (1. - quantile) * np.maximum(-prediction_underflow, 0.)

  quantile_loss = weighted_errors.mean()
  normaliser = y.abs().mean()

  return 2 * quantile_loss / normaliser


# OS related functions.
def create_folder_if_not_exist(directory):
  """Creates folder if it doesn't exist.

  Args:
    directory: Folder path to create.
  """
  # Also creates directories recursively
  pathlib.Path(directory).mkdir(parents=True, exist_ok=True)


# Tensorflow related functions - TF2 compatible
def get_default_tensorflow_config(tf_device='gpu', gpu_id=0):
  """Creates tensorflow config for graphs to run on CPU or GPU.
  
  Note: This function is kept for backward compatibility but is mostly
  unnecessary in TF2. GPU configuration should be done via tf.config API.

  Args:
    tf_device: 'cpu' or 'gpu'
    gpu_id: GPU ID to use if relevant

  Returns:
    None (TF2 doesn't use ConfigProto)
  """

  if tf_device == 'cpu':
    # Disable GPU
    tf.config.set_visible_devices([], 'GPU')
    print('Configured to use CPU')
  else:
    # Configure GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
      try:
        # Use specific GPU if multiple available
        if gpu_id < len(gpus):
          tf.config.set_visible_devices(gpus[gpu_id], 'GPU')
          # Enable memory growth
          tf.config.experimental.set_memory_growth(gpus[gpu_id], True)
          print('Configured to use GPU ID={}'.format(gpu_id))
        else:
          print('GPU ID {} not available, using GPU 0'.format(gpu_id))
          tf.config.set_visible_devices(gpus[0], 'GPU')
          tf.config.experimental.set_memory_growth(gpus[0], True)
      except RuntimeError as e:
        print('GPU configuration error: {}'.format(e))
    else:
      print('No GPUs available, using CPU')

  return None  # TF2 doesn't use ConfigProto


def save(tf_session, model_folder, cp_name, scope=None):
  """Saves Tensorflow graph to checkpoint.
  
  Note: This function is deprecated in TF2. Use model.save_weights() instead.
  Kept for backward compatibility but will raise a warning.

  Args:
    tf_session: Session containing graph (ignored in TF2)
    model_folder: Folder to save models
    cp_name: Name of Tensorflow checkpoint
    scope: Variable scope containing variables to save (ignored in TF2)
  """
  print('Warning: save() function is deprecated in TF2.')
  print('Please use model.save_weights() directly instead.')
  print('Skipping save operation.')


def load(tf_session, model_folder, cp_name, scope=None, verbose=False):
  """Loads Tensorflow graph from checkpoint.
  
  Note: This function is deprecated in TF2. Use model.load_weights() instead.
  Kept for backward compatibility but will raise a warning.

  Args:
    tf_session: Session to load graph into (ignored in TF2)
    model_folder: Folder containing serialised model
    cp_name: Name of Tensorflow checkpoint
    scope: Variable scope to use (ignored in TF2)
    verbose: Whether to print additional debugging information
  """
  print('Warning: load() function is deprecated in TF2.')
  print('Please use model.load_weights() directly instead.')
  print('Skipping load operation.')


def print_weights_in_checkpoint(model_folder, cp_name):
  """Prints all weights in Tensorflow checkpoint.
  
  Note: This function is deprecated in TF2 as checkpoint format has changed.

  Args:
    model_folder: Folder containing checkpoint
    cp_name: Name of checkpoint
  """
  print('Warning: print_weights_in_checkpoint() is deprecated in TF2.')
  print('TF2 uses HDF5 format for weights. Use h5py to inspect if needed.')