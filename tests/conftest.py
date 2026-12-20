"""Keep the synthetic suite small enough for a laptop."""

import torch

torch.set_num_threads(min(2, torch.get_num_threads()))
