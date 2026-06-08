# coding=utf-8
# TensorFlow 2.x version of Temporal Fusion Transformer Model

"""Temporal Fusion Transformer Model - TensorFlow 2.x version.

Contains the full TFT architecture and associated components. Defines functions
for training, evaluation and prediction using simple Pandas Dataframe inputs.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import gc
import json
import os
import shutil

import data_formatters.base
import libs.utils as utils
import numpy as np
import pandas as pd
import tensorflow as tf

# Layer definitions.
K = tf.keras.backend
Add = tf.keras.layers.Add
LayerNorm = tf.keras.layers.LayerNormalization
Dense = tf.keras.layers.Dense
Multiply = tf.keras.layers.Multiply
Dropout = tf.keras.layers.Dropout
Activation = tf.keras.layers.Activation
Lambda = tf.keras.layers.Lambda
Concatenate = tf.keras.layers.Concatenate

# Default input types.
InputTypes = data_formatters.base.InputTypes


# Helper function for TF2 shape handling
def get_shape_list(tensor):
  """Gets shape of tensor as a list, compatible with TF2.
  
  Args:
    tensor: TensorFlow tensor or KerasTensor
    
  Returns:
    List of dimensions
  """
  if hasattr(tensor, 'get_shape'):
    # TF1 style
    return tensor.get_shape().as_list()
  elif hasattr(tensor.shape, 'as_list'):
    # TF2 eager tensor
    return tensor.shape.as_list()
  else:
    # TF2 KerasTensor - use K.int_shape for static shape
    shape = K.int_shape(tensor)
    if shape is None:
      return list(tensor.shape)
    return list(shape)


# Layer utility functions.
def linear_layer(size,
                 activation=None,
                 use_time_distributed=False,
                 use_bias=True):
  """Returns simple Keras linear layer."""
  linear = tf.keras.layers.Dense(size, activation=activation, use_bias=use_bias)
  if use_time_distributed:
    linear = tf.keras.layers.TimeDistributed(linear)
  return linear


def apply_gating_layer(x,
                       hidden_layer_size,
                       dropout_rate=None,
                       use_time_distributed=True,
                       activation=None):
  """Applies a Gated Linear Unit (GLU) to an input."""
  
  if dropout_rate is not None:
    x = tf.keras.layers.Dropout(dropout_rate)(x)

  if use_time_distributed:
    activation_layer = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(hidden_layer_size, activation=activation))(x)
    gated_layer = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(hidden_layer_size, activation='sigmoid'))(x)
  else:
    activation_layer = tf.keras.layers.Dense(
        hidden_layer_size, activation=activation)(x)
    gated_layer = tf.keras.layers.Dense(
        hidden_layer_size, activation='sigmoid')(x)

  return Multiply()([activation_layer, gated_layer]), gated_layer


def add_and_norm(x_list):
  """Applies skip connection followed by layer normalisation."""
  tmp = Add()(x_list)
  tmp = LayerNorm()(tmp)
  return tmp


def gated_residual_network(x,
                           hidden_layer_size,
                           output_size=None,
                           dropout_rate=None,
                           use_time_distributed=True,
                           additional_context=None,
                           return_gate=False):
  """Applies the gated residual network (GRN) as defined in paper."""

  # Setup skip connection
  if output_size is None:
    output_size = hidden_layer_size
    skip = x
  else:
    linear = Dense(output_size)
    if use_time_distributed:
      linear = tf.keras.layers.TimeDistributed(linear)
    skip = linear(x)

  # Apply feedforward network
  hidden = linear_layer(
      hidden_layer_size,
      activation=None,
      use_time_distributed=use_time_distributed)(x)
  
  if additional_context is not None:
    hidden = hidden + linear_layer(
        hidden_layer_size,
        activation=None,
        use_time_distributed=use_time_distributed,
        use_bias=False)(additional_context)
  
  hidden = tf.keras.layers.Activation('elu')(hidden)
  hidden = linear_layer(
      hidden_layer_size,
      activation=None,
      use_time_distributed=use_time_distributed)(hidden)

  gating_layer, gate = apply_gating_layer(
      hidden,
      output_size,
      dropout_rate=dropout_rate,
      use_time_distributed=use_time_distributed,
      activation=None)

  if return_gate:
    return add_and_norm([skip, gating_layer]), gate
  else:
    return add_and_norm([skip, gating_layer])


# Attention Components.
def get_decoder_mask(self_attn_inputs):
  """Returns causal mask to apply for self-attention layer."""
  def compute_mask(x):
    len_s = tf.shape(x)[1]
    bs = tf.shape(x)[:1]
    mask = K.cumsum(tf.eye(len_s, batch_shape=bs), axis=1)
    return mask
  
  return Lambda(compute_mask)(self_attn_inputs)


class ScaledDotProductAttention():
  """Defines scaled dot product attention layer."""

  def __init__(self, attn_dropout=0.0):
    self.dropout = Dropout(attn_dropout)
    self.activation = Activation('sigmoid')

  def __call__(self, q, k, v, mask=None):
    """Applies scaled dot product attention."""
    
    # Compute temperature scaling
    temper = Lambda(lambda x: tf.sqrt(tf.cast(tf.shape(x)[-1], tf.float32)))(k)
    
    # Compute attention scores
    attn = Lambda(lambda x: K.batch_dot(x[0], x[1], axes=[2, 2]) / x[2])([q, k, temper])
    
    # Apply mask if provided
    if mask is not None:
      mmask = Lambda(lambda x: (-1e9) * (1. - K.cast(x, 'float32')))(mask)
      attn = Add()([attn, mmask])
    
    attn = self.activation(attn)
    attn = self.dropout(attn)
    
    output = Lambda(lambda x: K.batch_dot(x[0], x[1]))([attn, v])
    return output, attn


class InterpretableMultiHeadAttention():
  """Defines interpretable multi-head attention layer."""

  def __init__(self, n_head, d_model, dropout):
    self.n_head = n_head
    self.d_k = self.d_v = d_model // n_head
    self.dropout = dropout

    self.qs_layers = []
    self.ks_layers = []
    self.vs_layers = []

    vs_layer = Dense(self.d_v, use_bias=False)

    for _ in range(n_head):
      self.qs_layers.append(Dense(self.d_k, use_bias=False))
      self.ks_layers.append(Dense(self.d_k, use_bias=False))
      self.vs_layers.append(vs_layer)

    self.attention = ScaledDotProductAttention()
    self.w_o = Dense(d_model, use_bias=False)

  def __call__(self, q, k, v, mask=None):
    """Applies interpretable multihead attention."""
    n_head = self.n_head

    heads = []
    attns = []
    for i in range(n_head):
      qs = self.qs_layers[i](q)
      ks = self.ks_layers[i](k)
      vs = self.vs_layers[i](v)
      head, attn = self.attention(qs, ks, vs, mask)

      head_dropout = Dropout(self.dropout)(head)
      heads.append(head_dropout)
      attns.append(attn)

    # Combine heads
    if n_head > 1:
      head = Lambda(lambda x: tf.concat(x, axis=-1))(heads)
      attn = Lambda(lambda x: tf.stack(x, axis=1))(attns)
    else:
      head = heads[0]
      attn = attns[0]

    outputs = self.w_o(head)
    outputs = Dropout(self.dropout)(outputs)

    return outputs, attn


class TFTDataCache(object):
  """Caches data for the TFT."""

  _data_cache = {}

  @classmethod
  def update(cls, data, key):
    cls._data_cache[key] = data

  @classmethod
  def get(cls, key):
    return cls._data_cache[key].copy()

  @classmethod
  def contains(cls, key):
    return key in cls._data_cache


class TemporalFusionTransformer(object):
  """Defines Temporal Fusion Transformer."""

  def __init__(self, raw_params, use_cudnn=False):
    """Builds TFT from parameters."""

    self.name = self.__class__.__name__
    params = dict(raw_params)

    # Data parameters
    self.time_steps = int(params['total_time_steps'])
    self.input_size = int(params['input_size'])
    self.output_size = int(params['output_size'])
    self.category_counts = json.loads(str(params['category_counts']))
    self.n_multiprocessing_workers = int(params['multiprocessing_workers'])

    # Relevant indices for TFT
    self._input_obs_loc = json.loads(str(params['input_obs_loc']))
    self._static_input_loc = json.loads(str(params['static_input_loc']))
    self._known_regular_input_idx = json.loads(str(params['known_regular_inputs']))
    self._known_categorical_input_idx = json.loads(str(params['known_categorical_inputs']))

    self.column_definition = params['column_definition']

    # Network params
    self.quantiles = [0.1, 0.5, 0.9]
    self.use_cudnn = use_cudnn
    self.hidden_layer_size = int(params['hidden_layer_size'])
    self.dropout_rate = float(params['dropout_rate'])
    self.max_gradient_norm = float(params['max_gradient_norm'])
    self.learning_rate = float(params['learning_rate'])
    self.minibatch_size = int(params['minibatch_size'])
    self.num_epochs = int(params['num_epochs'])
    self.early_stopping_patience = int(params['early_stopping_patience'])

    self.num_encoder_steps = int(params['num_encoder_steps'])
    self.num_stacks = int(params['stack_size'])
    self.num_heads = int(params['num_heads'])

    # Serialisation options
    self._temp_folder = os.path.join(params['model_folder'], 'tmp')
    self.reset_temp_folder()

    # Extra components
    self._input_placeholder = None
    self._attention_components = None
    self._attention_model = None

    print('*** {} params ***'.format(self.name))
    for k in params:
      print('# {} = {}'.format(k, params[k]))

    # Build model
    self.model = self.build_model()

  def get_tft_embeddings(self, all_inputs):
    """Transforms raw inputs to embeddings."""

    time_steps = self.time_steps

    # Sanity checks
    for i in self._known_regular_input_idx:
      if i in self._input_obs_loc:
        raise ValueError('Observation cannot be known a priori!')
    for i in self._input_obs_loc:
      if i in self._static_input_loc:
        raise ValueError('Observation cannot be static!')

    input_shape = get_shape_list(all_inputs)
    if input_shape[-1] != self.input_size:
      raise ValueError(
          'Illegal number of inputs! Inputs observed={}, expected={}'.format(
              input_shape[-1], self.input_size))

    num_categorical_variables = len(self.category_counts)
    num_regular_variables = self.input_size - num_categorical_variables

    embedding_sizes = [self.hidden_layer_size for _ in self.category_counts]

    embeddings = []
    for i in range(num_categorical_variables):
      embedding = tf.keras.Sequential([
          tf.keras.layers.InputLayer([time_steps]),
          tf.keras.layers.Embedding(
              self.category_counts[i],
              embedding_sizes[i],
              input_length=time_steps,
              dtype=tf.float32)
      ])
      embeddings.append(embedding)

    regular_inputs = all_inputs[:, :, :num_regular_variables]
    categorical_inputs = all_inputs[:, :, num_regular_variables:]

    embedded_inputs = [
        embeddings[i](categorical_inputs[..., i])
        for i in range(num_categorical_variables)
    ]

    # Static inputs
    if self._static_input_loc:
      static_inputs = [
          tf.keras.layers.Dense(self.hidden_layer_size)(regular_inputs[:, 0, i:i + 1])
          for i in range(num_regular_variables) if i in self._static_input_loc
      ] + [
          embedded_inputs[i][:, 0, :]
          for i in range(num_categorical_variables)
          if i + num_regular_variables in self._static_input_loc
      ]
      static_inputs = Lambda(lambda x: tf.stack(x, axis=1))(static_inputs)
    else:
      static_inputs = None

    def convert_real_to_embedding(x):
      return tf.keras.layers.TimeDistributed(
          tf.keras.layers.Dense(self.hidden_layer_size))(x)

    # Targets
    obs_inputs = Lambda(lambda x: tf.stack(x, axis=-1))([
        convert_real_to_embedding(regular_inputs[..., i:i + 1])
        for i in self._input_obs_loc
    ])

    # Observed (a priori unknown) inputs
    wired_embeddings = []
    for i in range(num_categorical_variables):
      if i not in self._known_categorical_input_idx and \
         i + num_regular_variables not in self._input_obs_loc:
        e = embeddings[i](categorical_inputs[:, :, i])
        wired_embeddings.append(e)

    unknown_inputs = []
    regular_inputs_shape = get_shape_list(regular_inputs)
    for i in range(regular_inputs_shape[-1]):
      if i not in self._known_regular_input_idx and i not in self._input_obs_loc:
        e = convert_real_to_embedding(regular_inputs[..., i:i + 1])
        unknown_inputs.append(e)

    if unknown_inputs + wired_embeddings:
      unknown_inputs = Lambda(lambda x: tf.stack(x, axis=-1))(
          unknown_inputs + wired_embeddings)
    else:
      unknown_inputs = None

    # A priori known inputs
    known_regular_inputs = [
        convert_real_to_embedding(regular_inputs[..., i:i + 1])
        for i in self._known_regular_input_idx
        if i not in self._static_input_loc
    ]
    known_categorical_inputs = [
        embedded_inputs[i]
        for i in self._known_categorical_input_idx
        if i + num_regular_variables not in self._static_input_loc
    ]

    known_combined_layer = Lambda(lambda x: tf.stack(x, axis=-1))(
        known_regular_inputs + known_categorical_inputs)

    return unknown_inputs, known_combined_layer, obs_inputs, static_inputs

  def _get_single_col_by_type(self, input_type):
    return utils.get_single_col_by_input_type(input_type, self.column_definition)

  def training_data_cached(self):
    return TFTDataCache.contains('train') and TFTDataCache.contains('valid')

  def cache_batched_data(self, data, cache_key, num_samples=-1):
    if num_samples > 0:
      TFTDataCache.update(
          self._batch_sampled_data(data, max_samples=num_samples), cache_key)
    else:
      TFTDataCache.update(self._batch_data(data), cache_key)
    print('Cached data "{}" updated'.format(cache_key))

  def _batch_sampled_data(self, data, max_samples):
    """Samples segments into a compatible format."""

    if max_samples < 1:
      raise ValueError('Illegal number of samples specified! samples={}'.format(max_samples))

    id_col = self._get_single_col_by_type(InputTypes.ID)
    time_col = self._get_single_col_by_type(InputTypes.TIME)

    data.sort_values(by=[id_col, time_col], inplace=True)

    print('Getting valid sampling locations.')
    valid_sampling_locations = []
    split_data_map = {}
    for identifier, df in data.groupby(id_col):
      num_entries = len(df)
      if num_entries >= self.time_steps:
        valid_sampling_locations += [
            (identifier, self.time_steps + i)
            for i in range(num_entries - self.time_steps + 1)
        ]
      split_data_map[identifier] = df

    inputs = np.zeros((max_samples, self.time_steps, self.input_size))
    outputs = np.zeros((max_samples, self.time_steps, self.output_size))
    time = np.empty((max_samples, self.time_steps, 1), dtype=object)
    identifiers = np.empty((max_samples, self.time_steps, 1), dtype=object)

    if max_samples > 0 and len(valid_sampling_locations) > max_samples:
      print('Extracting {} samples...'.format(max_samples))
      ranges = [
          valid_sampling_locations[i] for i in np.random.choice(
              len(valid_sampling_locations), max_samples, replace=False)
      ]
    else:
      ranges = valid_sampling_locations

    target_col = self._get_single_col_by_type(InputTypes.TARGET)
    input_cols = [
        tup[0] for tup in self.column_definition
        if tup[2] not in {InputTypes.ID, InputTypes.TIME}
    ]

    for i, tup in enumerate(ranges):
      identifier, start_idx = tup
      sliced = split_data_map[identifier].iloc[start_idx - self.time_steps:start_idx]
      inputs[i, :, :] = sliced[input_cols]
      outputs[i, :, :] = sliced[[target_col]]
      time[i, :, 0] = sliced[time_col]
      identifiers[i, :, 0] = sliced[id_col]

    sampled_data = {
        'inputs': inputs,
        'outputs': outputs[:, self.num_encoder_steps:, :],
        'active_entries': np.ones_like(outputs[:, self.num_encoder_steps:, :]),
        'time': time,
        'identifier': identifiers
    }

    return sampled_data

  def _batch_data(self, data):
    """Batches data for training."""

    def _batch_single_entity(input_data):
      time_steps = len(input_data)
      lags = self.time_steps
      x = input_data.values
      if time_steps >= lags:
        return np.stack(
            [x[i:time_steps - (lags - 1) + i, :] for i in range(lags)], axis=1)
      else:
        return None

    id_col = self._get_single_col_by_type(InputTypes.ID)
    time_col = self._get_single_col_by_type(InputTypes.TIME)
    target_col = self._get_single_col_by_type(InputTypes.TARGET)
    input_cols = [
        tup[0] for tup in self.column_definition
        if tup[2] not in {InputTypes.ID, InputTypes.TIME}
    ]

    data_map = {}
    for _, sliced in data.groupby(id_col):
      col_mappings = {
          'identifier': [id_col],
          'time': [time_col],
          'outputs': [target_col],
          'inputs': input_cols
      }

      for k in col_mappings:
        cols = col_mappings[k]
        arr = _batch_single_entity(sliced[cols].copy())

        if k not in data_map:
          data_map[k] = [arr]
        else:
          data_map[k].append(arr)

    for k in data_map:
      data_map[k] = np.concatenate(data_map[k], axis=0)

    data_map['outputs'] = data_map['outputs'][:, self.num_encoder_steps:, :]

    active_entries = np.ones_like(data_map['outputs'])
    data_map['active_entries'] = active_entries

    return data_map

  def _get_active_locations(self, x):
    return (np.sum(x, axis=-1) > 0.0) * 1.0

  def _build_base_graph(self):
    """Returns graph defining layers of the TFT."""

    time_steps = self.time_steps
    combined_input_size = self.input_size
    encoder_steps = self.num_encoder_steps

    all_inputs = tf.keras.layers.Input(shape=(time_steps, combined_input_size,))

    unknown_inputs, known_combined_layer, obs_inputs, static_inputs = \
        self.get_tft_embeddings(all_inputs)

    # Historical inputs
    if unknown_inputs is not None:
      historical_inputs = Concatenate(axis=-1)([
          unknown_inputs[:, :encoder_steps, :],
          known_combined_layer[:, :encoder_steps, :],
          obs_inputs[:, :encoder_steps, :]
      ])
    else:
      historical_inputs = Concatenate(axis=-1)([
          known_combined_layer[:, :encoder_steps, :],
          obs_inputs[:, :encoder_steps, :]
      ])

    future_inputs = known_combined_layer[:, encoder_steps:, :]

    def static_combine_and_mask(embedding):
      num_static = K.int_shape(embedding)[1]
      flatten = tf.keras.layers.Flatten()(embedding)

      mlp_outputs = gated_residual_network(
          flatten,
          self.hidden_layer_size,
          output_size=num_static,
          dropout_rate=self.dropout_rate,
          use_time_distributed=False,
          additional_context=None)

      sparse_weights = tf.keras.layers.Activation('sigmoid')(mlp_outputs)
      sparse_weights = Lambda(lambda x: K.expand_dims(x, axis=-1))(sparse_weights)

      trans_emb_list = []
      for i in range(num_static):
        e = gated_residual_network(
            embedding[:, i:i + 1, :],
            self.hidden_layer_size,
            dropout_rate=self.dropout_rate,
            use_time_distributed=False)
        trans_emb_list.append(e)

      transformed_embedding = Concatenate(axis=1)(trans_emb_list)
      combined = Multiply()([sparse_weights, transformed_embedding])
      static_vec = Lambda(lambda x: K.sum(x, axis=1))(combined)

      return static_vec, sparse_weights

    static_encoder, static_weights = static_combine_and_mask(static_inputs)

    static_context_variable_selection = gated_residual_network(
        static_encoder, self.hidden_layer_size,
        dropout_rate=self.dropout_rate, use_time_distributed=False)
    static_context_enrichment = gated_residual_network(
        static_encoder, self.hidden_layer_size,
        dropout_rate=self.dropout_rate, use_time_distributed=False)
    static_context_state_h = gated_residual_network(
        static_encoder, self.hidden_layer_size,
        dropout_rate=self.dropout_rate, use_time_distributed=False)
    static_context_state_c = gated_residual_network(
        static_encoder, self.hidden_layer_size,
        dropout_rate=self.dropout_rate, use_time_distributed=False)

    def lstm_combine_and_mask(embedding):
      shape_tuple = K.int_shape(embedding)
      num_inputs = shape_tuple[3]
      
      flatten = Lambda(lambda x: K.reshape(
          x, [-1, tf.shape(x)[1], x.shape[2] * x.shape[3]]))(embedding)

      expanded_static_context = Lambda(lambda x: K.expand_dims(x, axis=1))(
          static_context_variable_selection)

      mlp_outputs, static_gate = gated_residual_network(
          flatten,
          self.hidden_layer_size,
          output_size=num_inputs,
          dropout_rate=self.dropout_rate,
          use_time_distributed=True,
          additional_context=expanded_static_context,
          return_gate=True)

      sparse_weights = tf.keras.layers.Activation('sigmoid')(mlp_outputs)
      sparse_weights = Lambda(lambda x: tf.expand_dims(x, axis=2))(sparse_weights)

      trans_emb_list = []
      for i in range(num_inputs):
        grn_output = gated_residual_network(
            embedding[..., i],
            self.hidden_layer_size,
            dropout_rate=self.dropout_rate,
            use_time_distributed=True)
        trans_emb_list.append(grn_output)

      transformed_embedding = Lambda(lambda x: tf.stack(x, axis=-1))(trans_emb_list)
      combined = Multiply()([sparse_weights, transformed_embedding])
      temporal_ctx = Lambda(lambda x: K.sum(x, axis=-1))(combined)

      return temporal_ctx, sparse_weights, static_gate

    historical_features, historical_flags, _ = lstm_combine_and_mask(historical_inputs)
    future_features, future_flags, _ = lstm_combine_and_mask(future_inputs)

    # LSTM layer - TF2 uses standard LSTM
    lstm = tf.keras.layers.LSTM(
        self.hidden_layer_size,
        return_sequences=True,
        return_state=True,
        activation='tanh',
        recurrent_activation='sigmoid',
        recurrent_dropout=0,
        unroll=False,
        use_bias=True)

    history_lstm, state_h, state_c = lstm(
        historical_features,
        initial_state=[static_context_state_h, static_context_state_c])

    lstm2 = tf.keras.layers.LSTM(
        self.hidden_layer_size,
        return_sequences=True,
        return_state=False,
        activation='tanh',
        recurrent_activation='sigmoid',
        recurrent_dropout=0,
        unroll=False,
        use_bias=True)

    future_lstm = lstm2(future_features, initial_state=[state_h, state_c])

    lstm_layer = Concatenate(axis=1)([history_lstm, future_lstm])
    input_embeddings = Concatenate(axis=1)([historical_features, future_features])

    lstm_layer, _ = apply_gating_layer(
        lstm_layer, self.hidden_layer_size, self.dropout_rate, activation=None)
    temporal_feature_layer = add_and_norm([lstm_layer, input_embeddings])

    # Static enrichment
    expanded_static_context = Lambda(lambda x: K.expand_dims(x, axis=1))(
        static_context_enrichment)
    enriched, _ = gated_residual_network(
        temporal_feature_layer,
        self.hidden_layer_size,
        dropout_rate=self.dropout_rate,
        use_time_distributed=True,
        additional_context=expanded_static_context,
        return_gate=True)

    # Decoder self attention
    self_attn_layer = InterpretableMultiHeadAttention(
        self.num_heads, self.hidden_layer_size, dropout=self.dropout_rate)

    mask = get_decoder_mask(enriched)
    x, self_att = self_attn_layer(enriched, enriched, enriched, mask=mask)

    x, _ = apply_gating_layer(
        x, self.hidden_layer_size,
        dropout_rate=self.dropout_rate, activation=None)
    x = add_and_norm([x, enriched])

    # Nonlinear processing
    decoder = gated_residual_network(
        x, self.hidden_layer_size,
        dropout_rate=self.dropout_rate, use_time_distributed=True)

    # Final skip connection
    decoder, _ = apply_gating_layer(decoder, self.hidden_layer_size, activation=None)
    transformer_layer = add_and_norm([decoder, temporal_feature_layer])

    # Attention components
    attention_components = {
        'decoder_self_attn': self_att,
        'static_flags': static_weights[..., 0],
        'historical_flags': historical_flags[..., 0, :],
        'future_flags': future_flags[..., 0, :]
    }

    return transformer_layer, all_inputs, attention_components

  def build_model(self):
    """Build model and defines training losses."""

    with tf.name_scope(self.name):
      transformer_layer, all_inputs, attention_components = self._build_base_graph()

      outputs = tf.keras.layers.TimeDistributed(
          tf.keras.layers.Dense(self.output_size * len(self.quantiles)))(
              transformer_layer[..., self.num_encoder_steps:, :])

      self._attention_components = attention_components

      adam = tf.keras.optimizers.Adam(
          learning_rate=self.learning_rate,
          clipnorm=self.max_gradient_norm)

      model = tf.keras.Model(inputs=all_inputs, outputs=outputs)
      print(model.summary())

      valid_quantiles = self.quantiles
      output_size = self.output_size

      class QuantileLossCalculator(object):
        """Computes the combined quantile loss for prespecified quantiles."""

        def __init__(self, quantiles):
          self.quantiles = quantiles

        def quantile_loss(self, a, b):
          """Returns quantile loss for specified quantiles."""
          quantiles_used = set(self.quantiles)
          loss = 0.
          for i, quantile in enumerate(valid_quantiles):
            if quantile in quantiles_used:
              loss += utils.tensorflow_quantile_loss(
                  a[..., output_size * i:output_size * (i + 1)],
                  b[..., output_size * i:output_size * (i + 1)], quantile)
          return loss

      quantile_loss = QuantileLossCalculator(valid_quantiles).quantile_loss

      # TF2: sample_weight_mode has been removed in recent versions
      # Sample weights are now automatically inferred from the input
      model.compile(loss=quantile_loss, optimizer=adam)

      self._input_placeholder = all_inputs
      
      # TF2: Create separate model for attention extraction
      attention_outputs = [attention_components[k] for k in attention_components]
      self._attention_model = tf.keras.Model(
          inputs=all_inputs, outputs=attention_outputs)

    return model

  def fit(self, train_df=None, valid_df=None):
    """Fits deep neural network for given training and validation data."""

    print('*** Fitting {} ***'.format(self.name))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=self.early_stopping_patience,
            min_delta=1e-4),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=self.get_keras_saved_path(self._temp_folder),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True),
        tf.keras.callbacks.TerminateOnNaN()
    ]

    print('Getting batched_data')
    if train_df is None:
      print('Using cached training data')
      train_data = TFTDataCache.get('train')
    else:
      train_data = self._batch_data(train_df)

    if valid_df is None:
      print('Using cached validation data')
      valid_data = TFTDataCache.get('valid')
    else:
      valid_data = self._batch_data(valid_df)

    print('Using keras standard fit')

    def _unpack(data):
      return data['inputs'], data['outputs'], \
          self._get_active_locations(data['active_entries'])

    data, labels, active_flags = _unpack(train_data)
    val_data, val_labels, val_flags = _unpack(valid_data)

    print("Training data shape:", data.shape)
    print("Training labels shape:", labels.shape)
    print("Validation data shape:", val_data.shape)
    print("Validation labels shape:", val_labels.shape)

    # TF2/Keras 3: use_multiprocessing and workers parameters have been removed
    # Multiprocessing is now handled automatically by Keras
    self.model.fit(
        x=data,
        y=np.concatenate([labels, labels, labels], axis=-1),
        sample_weight=active_flags,
        epochs=self.num_epochs,
        batch_size=self.minibatch_size,
        validation_data=(val_data,
                         np.concatenate([val_labels, val_labels, val_labels], axis=-1),
                         val_flags),
        callbacks=callbacks,
        shuffle=True,
        verbose=1)

    # Load best checkpoint
    tmp_checkpoint = self.get_keras_saved_path(self._temp_folder)
    if os.path.exists(tmp_checkpoint):
      self.load(self._temp_folder, use_keras_loadings=True)
    else:
      print('Cannot load from {}, skipping ...'.format(self._temp_folder))

  def evaluate(self, data=None, eval_metric='loss'):
    """Applies evaluation metric to the training data."""

    if data is None:
      print('Using cached validation data')
      raw_data = TFTDataCache.get('valid')
    else:
      raw_data = self._batch_data(data)

    inputs = raw_data['inputs']
    outputs = raw_data['outputs']
    active_entries = self._get_active_locations(raw_data['active_entries'])

    # TF2/Keras 3: use_multiprocessing and workers have been removed
    metric_values = self.model.evaluate(
        x=inputs,
        y=np.concatenate([outputs, outputs, outputs], axis=-1),
        sample_weight=active_entries,
        verbose=0)

    # TF2: evaluate returns a scalar if only one metric
    if isinstance(metric_values, (int, float)):
      return metric_values
    
    metrics = pd.Series(metric_values, self.model.metrics_names)
    return metrics[eval_metric]

  def predict(self, df, return_targets=False):
    """Computes predictions for a given input dataset."""

    data = self._batch_data(df)

    inputs = data['inputs']
    time = data['time']
    identifier = data['identifier']
    outputs = data['outputs']

    combined = self.model.predict(
        inputs,
        workers=self.n_multiprocessing_workers,
        use_multiprocessing=True,
        batch_size=self.minibatch_size,
        verbose=0)

    if self.output_size != 1:
      raise NotImplementedError('Current version only supports 1D targets!')

    def format_outputs(prediction):
      """Returns formatted dataframes for prediction."""
      flat_prediction = pd.DataFrame(
          prediction[:, :, 0],
          columns=[
              't+{}'.format(i)
              for i in range(self.time_steps - self.num_encoder_steps)
          ])
      cols = list(flat_prediction.columns)
      flat_prediction['forecast_time'] = time[:, self.num_encoder_steps - 1, 0]
      flat_prediction['identifier'] = identifier[:, 0, 0]
      return flat_prediction[['forecast_time', 'identifier'] + cols]

    # Extract predictions for each quantile
    process_map = {
        'p{}'.format(int(q * 100)):
        combined[..., i * self.output_size:(i + 1) * self.output_size]
        for i, q in enumerate(self.quantiles)
    }

    if return_targets:
      process_map['targets'] = outputs

    return {k: format_outputs(process_map[k]) for k in process_map}

  def get_attention(self, df):
    """Computes TFT attention weights for a given dataset."""

    data = self._batch_data(df)
    inputs = data['inputs']
    identifiers = data['identifier']
    time = data['time']

    def get_batch_attention_weights(input_batch):
      """Returns weights for a given minibatch of data."""
      # TF2: Use the attention model to extract attention weights
      attention_values = self._attention_model.predict(
          input_batch.astype(np.float32), verbose=0)
      
      attention_weights = {}
      attention_keys = list(self._attention_components.keys())
      for i, k in enumerate(attention_keys):
        attention_weights[k] = attention_values[i]
      
      return attention_weights

    # Compute number of batches
    batch_size = self.minibatch_size
    n = inputs.shape[0]
    num_batches = n // batch_size
    if n - (num_batches * batch_size) > 0:
      num_batches += 1

    # Split up inputs into batches
    batched_inputs = [
        inputs[i * batch_size:(i + 1) * batch_size, ...]
        for i in range(num_batches)
    ]

    # Get attention weights
    attention_by_batch = [
        get_batch_attention_weights(batch) for batch in batched_inputs
    ]
    
    attention_weights = {}
    for k in self._attention_components:
      attention_weights[k] = []
      for batch_weights in attention_by_batch:
        attention_weights[k].append(batch_weights[k])

      if len(attention_weights[k][0].shape) == 4:
        tmp = np.concatenate(attention_weights[k], axis=1)
      else:
        tmp = np.concatenate(attention_weights[k], axis=0)

      del attention_weights[k]
      gc.collect()
      attention_weights[k] = tmp

    attention_weights['identifiers'] = identifiers[:, 0, 0]
    attention_weights['time'] = time[:, :, 0]

    return attention_weights

  # Serialisation
  def reset_temp_folder(self):
    """Deletes and recreates folder with temporary Keras training outputs."""
    print('Resetting temp folder...')
    utils.create_folder_if_not_exist(self._temp_folder)
    if os.path.exists(self._temp_folder):
      shutil.rmtree(self._temp_folder)
    os.makedirs(self._temp_folder)

  def get_keras_saved_path(self, model_folder):
    """Returns path to keras checkpoint."""
    return os.path.join(model_folder, '{}.weights.h5'.format(self.name))

  def save(self, model_folder):
    """Saves optimal TFT weights."""
    utils.create_folder_if_not_exist(model_folder)
    save_path = os.path.join(model_folder, '{}.weights.h5'.format(self.name))
    self.model.save_weights(save_path)
    print('Model saved to: {}'.format(save_path))

  def load(self, model_folder, use_keras_loadings=False):
    """Loads TFT weights."""
    serialisation_path = self.get_keras_saved_path(model_folder)
    if os.path.exists(serialisation_path):
      print('Loading model from {}'.format(serialisation_path))
      self.model.load_weights(serialisation_path)
    else:
      print('Model file not found at {}'.format(serialisation_path))

  @classmethod
  def get_hyperparm_choices(cls):
    """Returns hyperparameter ranges for random search."""
    return {
        'dropout_rate': [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9],
        'hidden_layer_size': [10, 20, 40, 80, 160, 240, 320],
        'minibatch_size': [64, 128, 256],
        'learning_rate': [1e-4, 1e-3, 1e-2],
        'max_gradient_norm': [0.01, 1.0, 100.0],
        'num_heads': [1, 4],
        'stack_size': [1],
    }