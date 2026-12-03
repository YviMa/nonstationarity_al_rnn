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

    def get_coefficient_matrix(self, u):
            """Extract effective N x N coefficient matrix for the linear case.
    
            M == N, P == 0:
                Effective matrix is (diag(A) + W)^T.
            M != N, P == 0:
                Full pipeline obs -> latent -> dynamics -> obs gives
                effective matrix B @ (diag(A) + W) @ B^T  (in column-vector
                convention for prediction = matrix @ state).
            P > 0:
                Returns None (nonlinear).
    
            Returns
            -------
            coef_matrix : ndarray of shape (N, N), or None if nonlinear.
            """
            if self.P > 0:
                return None
    
            with torch.no_grad():
                weights_mod = self.weights_model(u).reshape((self.P_switch, self.P_switch))
                weights_new = self.W.clone()
                weights_new[:self.P_switch, :self.P_switch] = weights_mod 

                Aw = torch.diag(self.A) + weights_new  # (M, M)
    
                if self.M == self.N:
                    return Aw.cpu().numpy().T
    
                # M != N: obs -> latent via B, dynamics via Aw, latent -> obs via B^T
                # In row-vector terms: x_next = (x @ B) @ Aw^T @ B^T
                # For column-vector prediction = matrix @ state:
                # Transpose for col-vec: x_next = B @ Aw @ B^T @ x
                B = self.B  # (N, M)
                effective = B @ Aw @ B.t()  # (N, M) @ (M, M) @ (M, N) = (N, N)
                return effective.cpu().numpy()

            