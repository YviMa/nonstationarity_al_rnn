import torch
import torch.nn as nn
from alrnn import AL_RNN
import torch.nn.functional as F
    
class TimeDepALRNN(AL_RNN):
    """
    Wrapper class for AL_RNN that allows time dependent parameters of the last P_switch PWL units, learned via an MLP or another AL-RNN.
    """
    def __init__(self, M, P, N, d_input=0, pwl_timescale=None, temporal_input_target='all', P_switch=None, weights_model = "MLP", mlp_hidden_dim=20):
        super().__init__(M, P, N, d_input, pwl_timescale, temporal_input_target, P_switch)

        if weights_model == "MLP":
            self.weights_model = nn.Sequential(
                        nn.Linear(self.d_input, mlp_hidden_dim),
                        nn.ReLU(),
                        nn.Linear(mlp_hidden_dim, self.P_switch * self.P_switch),
                    )
            last_layer = self.weights_model[-1]
            nn.init.zeros_(last_layer.weight)
            nn.init.zeros_(last_layer.bias)
        elif weights_model == "AL-RNN":
            raise NotImplementedError
        else:
            raise ValueError("Not a valid weights_model.")

    def forward(self, z, u):
        batch_size = u.shape[0]
        weights_mod = self.weights_model(u).reshape((batch_size, self.P_switch, self.P_switch))
        weights_new = self.W.clone()
        weights_new = weights_new.expand(batch_size, -1, -1).clone()
        weights_new[...,-self.P_switch:, -self.P_switch:] = weights_mod 

        z_unactivated = torch.clone(z)
        if self.P > 0:
            z[..., -self.P:] = F.relu(z[..., -self.P:])
        out = self.A * z_unactivated + torch.bmm(z.unsqueeze(1), weights_new.transpose(-2, -1)).squeeze(1) + self.h

        return out