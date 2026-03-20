import torch
import torch.nn as nn


class LSTMStatePredictor(nn.Module):
    def __init__(
            self,
            state_dim: int,
            action_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 1,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.input_dim = state_dim + action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # ---- LSTM ----
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )

        # ---- state head ----
        self.state_head = nn.Linear(self.hidden_dim, self.state_dim)

    def forward(
            self,
            s_t: torch.Tensor,  # (B, D_s)
            a_t: torch.Tensor,  # (B, D_a)
            h: tuple | None = None,  # (h_t, c_t)
    ):
        """
        Returns:
            s_next: (B, D_s)
            h_next: (h_{t+1}, c_{t+1})
        """

        # ---- 1. concat input ----
        x = torch.cat([s_t, a_t], dim=-1)  # (B, D_s + D_a)

        # ---- 2. add sequence dim ----
        x = x.unsqueeze(1)  # (B, 1, D)

        # ---- 3. LSTM forward ----
        out, _ = self.lstm(x, h)

        # ---- 4. take last output (== h_{t+1}) ----
        h_new = out[:, -1, :]  # (B, hidden_dim)

        # ---- 5. predict next state ----
        s_next = self.state_head(h_new)  # (B, state_dim)

        return s_next


class LSTMDigitalTwin(nn.Module):
    def __init__(
            self,
            state_dim: int,
            action_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 4,
    ):
        super().__init__()

        if state_dim <= 0:
            raise ValueError("state_dim must be > 0")
        if action_dim <= 0:
            raise ValueError("action_dim must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0")

        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.input_dim = self.state_dim + self.action_dim
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        # LSTM backbone
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )

        # predict next state
        self.state_head = nn.Linear(self.hidden_dim, self.state_dim)

        # predict current reward
        self.reward_head = nn.Linear(self.hidden_dim, 1)

    def forward(
            self,
            s_t: torch.Tensor,  # (B, D_s)
            a_t: torch.Tensor,  # (B, D_a)
            h: tuple | None = None,  # ((num_layers,B,H), (num_layers,B,H))
    ):
        """
        Args:
            s_t: current state, shape (B, state_dim)
            a_t: current action, shape (B, action_dim)
            h: previous LSTM hidden state tuple (h_t, c_t), or None

        Returns:
            s_next: predicted next state, shape (B, state_dim)
            r_t: predicted reward, shape (B, 1)
            h_next: next hidden state tuple
        """
        if s_t.ndim != 2:
            raise ValueError(f"s_t must be 2D (B, D_s), got {tuple(s_t.shape)}")
        if a_t.ndim != 2:
            raise ValueError(f"a_t must be 2D (B, D_a), got {tuple(a_t.shape)}")

        if s_t.size(-1) != self.state_dim:
            raise ValueError(
                f"Last dim of s_t must be state_dim={self.state_dim}, got {s_t.size(-1)}"
            )
        if a_t.size(-1) != self.action_dim:
            raise ValueError(
                f"Last dim of a_t must be action_dim={self.action_dim}, got {a_t.size(-1)}"
            )
        if s_t.size(0) != a_t.size(0):
            raise ValueError(
                f"Batch size mismatch: s_t batch={s_t.size(0)}, a_t batch={a_t.size(0)}"
            )

        # concat current transition input
        x = torch.cat([s_t, a_t], dim=-1)  # (B, D_s + D_a)
        x = x.unsqueeze(1)  # (B, 1, D)

        # LSTM update
        out, h_next = self.lstm(x, h)

        # with seq_len = 1, last output is the new hidden representation
        z = out[:, -1, :]  # (B, hidden_dim)

        # two heads
        s_next = self.state_head(z)  # (B, state_dim)
        r_t = self.reward_head(z)  # (B, 1)

        return s_next, r_t
