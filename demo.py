import torch
import numpy as np
import matplotlib.pyplot as plt
from configuration_eidos import EidosConfig
from modeling_eidos import EidosForPrediction


def clean_state_dict(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod.model.model."):
            new_k = k.replace("_orig_mod.model.model.", "model.")
        elif k.startswith("_orig_mod.model."):
            new_k = k.replace("_orig_mod.model.", "")
        elif k.startswith("model.model."):
            new_k = k.replace("model.model.", "model.")
        else:
            new_k = k
        new_state_dict[new_k] = v
    return new_state_dict


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = "eidos.pt"
    history_len, pred_len = 512, 96

    # Model initialization
    config = EidosConfig(_attn_implementation='flash_attention_2')
    model = EidosForPrediction(config)

    # Load weights
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    sd = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(clean_state_dict(sd), strict=True)
    model.to(device).eval()

    # Generate synthetic data
    t = np.linspace(0, 100, history_len + pred_len)
    data = np.sin(t * 0.5) + np.random.normal(0, 0.1, size=t.shape)
    history_np = data[:history_len]

    # Preprocessing (Z-score normalization)
    x = torch.from_numpy(history_np).float().to(device).view(1, -1)
    mean, std = x.mean(), x.std() + 1e-5
    x_norm = (x - mean) / std

    # Inference
    print(f"Inference on {device}...")
    with torch.no_grad():
        # Output shape: [Batch, Quantiles, Horizon]
        forecast_norm = model.generate(input_ids=x_norm, max_new_tokens=pred_len)

    # Denormalization
    forecast = (forecast_norm * std + mean).cpu().numpy()[0]

    # Visualization
    plt.figure(figsize=(12, 5))
    plt.plot(np.arange(history_len), history_np, color='black', label='History', lw=1)

    x_future = np.arange(history_len, history_len + pred_len)
    plt.plot(x_future, forecast[4], color='blue', label='Median Forecast', lw=2)
    plt.fill_between(x_future, forecast[0], forecast[8], color='blue', alpha=0.1, label='80% Confidence')
    plt.fill_between(x_future, forecast[2], forecast[6], color='blue', alpha=0.2, label='50% Confidence')

    plt.title("Eidos Time Series Forecasting Demo")
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("demo_result.png")
    print("Result saved to demo_result.png")


if __name__ == "__main__":
    main()