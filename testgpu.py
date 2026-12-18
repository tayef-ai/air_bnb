"""GPU/CPU check, mirroring test.ipynb.

Uses CUDA when it is available, otherwise falls back to the CPU.
"""

import torch


def main() -> None:
    print(f"torch version : {torch.__version__}")
    print(f"built with CUDA: {torch.version.cuda is not None}")
    print(f"CUDA available : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version   : {torch.version.cuda}")
        print(f"device count   : {torch.cuda.device_count()}")
        print(f"device name    : {torch.cuda.get_device_name(0)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device         : {device}")

    # Small sanity check that computation actually runs on the chosen device.
    x = torch.randn(1024, 1024, device=device)
    y = x @ x.T
    print(f"matmul ok on {device}: shape={tuple(y.shape)}, device={y.device}")


if __name__ == "__main__":
    main()
