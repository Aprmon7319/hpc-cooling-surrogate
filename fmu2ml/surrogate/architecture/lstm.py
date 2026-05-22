"""
Phase 1: Baseline LSTM with temporal attention.

Architecture:
1. Input projection: maps concatenated features to hidden dimension
2. LSTM encoder: 2-layer LSTM captures temporal dependencies
3. Temporal attention: learned weighted average over time steps
4. Decoder MLP: projects to delta predictions for each future step
"""

from typing import Optional, Dict, Any
import torch
import torch.nn as nn

from .configs import LSTMConfig


class TemporalAttention(nn.Module):
    """
    Temporal attention mechanism for weighted aggregation over time steps.
    """
    
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )
    
    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lstm_out: (batch, seq_len, hidden_size)
        Returns:
            context: (batch, hidden_size) weighted sum over time
        """
        attn_weights = self.attention(lstm_out)  # (B, seq_len, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (B, hidden_size)
        return context


class BaselineLSTM(nn.Module):
    """
    Phase 1 Baseline LSTM with temporal attention.

    Architecture:
    1. Input projection: maps concatenated features to hidden dimension
    2. LSTM encoder: 2-layer LSTM captures temporal dependencies
    3. Temporal attention: learned weighted average over time steps
    4. Decoder MLP: projects to delta predictions for each future step
    
    Parameters
    ----------
    input_size : int
        Size of input features (n_inputs + n_outputs for concatenated history)
    output_size : int
        Number of output features to predict
    hidden_size : int
        Hidden dimension for LSTM and MLP layers
    num_layers : int
        Number of LSTM layers
    dropout : float
        Dropout rate
    prediction_steps : int
        Number of future time steps to predict
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        prediction_steps: int = 2,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.prediction_steps = prediction_steps

        # Input projection with layer norm
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.lstm_norm = nn.LayerNorm(hidden_size)

        # Temporal attention
        self.attention = TemporalAttention(hidden_size)

        # Decoder MLP
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.LayerNorm(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size * prediction_steps),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform."""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, seq_len, input_size) concatenated input + output history
            
        Returns:
            (batch, prediction_steps, output_size) predicted deltas
        """
        batch_size = x.shape[0]

        # Project input
        x = self.input_proj(x)  # (B, H, hidden)

        # LSTM encoding
        lstm_out, _ = self.lstm(x)  # (B, H, hidden)
        lstm_out = self.lstm_norm(lstm_out)

        # Attention over time steps
        context = self.attention(lstm_out)  # (B, hidden)

        # Decode to predictions
        out = self.decoder(context)  # (B, output_size * pred_steps)
        out = out.view(batch_size, self.prediction_steps, self.output_size)

        return out

    @classmethod
    def from_config(
        cls,
        config: LSTMConfig,
        input_size: int,
        output_size: int,
    ) -> 'BaselineLSTM':
        """
        Create model from configuration.
        
        Parameters
        ----------
        config : LSTMConfig
            Model configuration
        input_size : int
            Input feature size
        output_size : int
            Output feature size
            
        Returns
        -------
        BaselineLSTM
            Instantiated model
        """
        return cls(
            input_size=input_size,
            output_size=output_size,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_num_layers,
            dropout=config.lstm_dropout,
            prediction_steps=config.prediction_steps,
        )


def lstm(
    config: LSTMConfig,
    input_size: Optional[int] = None,
    output_size: Optional[int] = None,
    column_info: Optional[Dict[str, Any]] = None,
) -> BaselineLSTM:
    """
    Factory function to create Phase 1 BaselineLSTM model.
    
    Parameters
    ----------
    config : LSTMConfig
        Model configuration
    input_size : int, optional
        Input feature size (inferred from column_info if not provided)
    output_size : int, optional
        Output feature size (inferred from column_info if not provided)
    column_info : Dict[str, Any], optional
        Column information dictionary
        
    Returns
    -------
    BaselineLSTM
        Instantiated model
    """
    # Infer sizes from column_info if not provided
    if column_info is not None:
        if input_size is None:
            n_inputs = column_info.get('n_inputs', len(column_info.get('input_cols', [])))
            n_outputs = column_info.get('n_outputs', len(column_info.get('output_cols', [])))
            input_size = n_inputs + n_outputs  # Concatenated history
        if output_size is None:
            output_size = column_info.get('n_outputs', len(column_info.get('output_cols', [])))
    
    if input_size is None or output_size is None:
        raise ValueError("input_size and output_size must be provided or inferable from column_info")
    
    return BaselineLSTM.from_config(config, input_size, output_size)


__all__ = [
    'BaselineLSTM',
    'TemporalAttention',
    'lstm',
]