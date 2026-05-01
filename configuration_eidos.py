from typing import List
from transformers import PretrainedConfig


class EidosConfig(PretrainedConfig):
    model_type = "eidos"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
            self,
            input_size: int = 1,
            hidden_size: int = 384,
            intermediate_size: int = 1024,
            horizon_lengths: List[int] = [64],
            num_local_layers: int = 4,
            num_local_encoder_layers: int = 1,
            num_local_decoder_layers: int = 6,
            num_attention_heads: int = 12,
            num_key_value_heads: int = 12,
            hidden_act: str = "silu",
            max_position_embeddings: int = 4096,
            initializer_range: float = 0.02,
            layer_norm_eps: float = 1e-6,
            use_cache: bool = True,
            rope_theta: int = 10000,
            attention_dropout: float = 0.0,
            tie_word_embeddings: bool = False,
            apply_latent_loss: bool = True,
            latent_loss_weight: float = 0.1,
            apply_grounding_loss: bool = True,
            grounding_loss_weight: float = 0.1,
            quantiles: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            **kwargs,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_local_layers = num_local_layers
        self.num_local_encoder_layers = num_local_encoder_layers
        self.num_local_decoder_layers = num_local_decoder_layers
        self.num_attention_heads = num_attention_heads

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.window_size = horizon_lengths[0]
        if isinstance(horizon_lengths, int):
            horizon_lengths = [horizon_lengths]
        self.horizon_lengths = horizon_lengths
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.attention_dropout = attention_dropout
        self.apply_latent_loss = apply_latent_loss
        self.latent_loss_weight = latent_loss_weight
        self.apply_grounding_loss = apply_grounding_loss
        self.grounding_loss_weight = grounding_loss_weight
        self.quantiles = quantiles


        kwargs.pop('tie_word_embeddings', None)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
