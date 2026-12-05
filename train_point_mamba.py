"""Train the Point-Mamba (Point-LSTM with a Mamba core instead of the LSTM).

    python train_point_mamba.py --config configs/07_mamba/config.py

Data, loss, training loop, validation and plotting are exactly those of
train_point_lstm.py; only the model (utils/model_point_mamba.py) differs.
"""

from train_point_lstm import POINT_LSTM_SOURCES, main

if __name__ == "__main__":
    main(
        default_config="configs/07_mamba/config.py",
        source_files=(
            "train_point_mamba.py",
            *POINT_LSTM_SOURCES,
            "utils/model_point_mamba.py",
            "utils/model_mamba.py",
        ),
        description="Train the Point-Mamba.",
    )
