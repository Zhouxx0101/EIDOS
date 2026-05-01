# EIDOS: Latent-Space Predictive Learning for Time-Series Foundation Models

This is the official implementation of **EIDOS**, a simple foundation model family for time series forecasting that shifts the learning objective from raw observation prediction to **latent-space predictive learning**.

## Quick Start

### Basic Usage

```python
import torch
from configuration_eidos import EidosConfig
from modeling_eidos import EidosForPrediction

# 1. Initialize Model
device = "cuda" if torch.cuda.is_available() else "cpu"
config = EidosConfig(_attn_implementation='flash_attention_2')
model = EidosForPrediction(config)
# model.load_state_dict(torch.load("path/to/checkpoint.pt")) # Load your weights here
model.to(device).eval()

# 2. Prepare Data (Batch, Seq_Len)
# Note: Input should be Z-score normalized for optimal performance
x = torch.randn(1, 512) 

# 3. Inference
with torch.no_grad():
    # Returns probabilistic forecasts: [Batch, Quantiles, Horizon]
    forecast = model.generate(input_ids=x, max_new_tokens=96)

print(forecast.shape) # torch.Size([1, 9, 96])
```

## Running the Demo

We provide a standalone `demo.py` script to test the model and visualize the results.

1. Place your checkpoint file as `eidos.pt` in the root directory.
2. Run the demo script:

```bash
python demo.py
```

The script generates a synthetic sine wave, performs normalization, and saves a visualization as `demo_result.png`. The plot displays the historical sequence along with the predicted median and confidence intervals (80% and 50% CI).

## Core Components

- **SiGLU Tokenizer**: High-resolution point-wise encoding using sine-activated Gated Linear Units.
- **Latent-Space Predictor**: Causal Transformer backbone trained to predict the evolution of structured latent states.
- **Probabilistic Head**: Residual prediction head producing multi-quantile forecasts for robust uncertainty estimation.
