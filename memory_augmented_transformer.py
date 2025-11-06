# Memory-Augmented Transformer Implementation (updated)
# Compatible with HuggingFace Transformers

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Tuple, Dict, List, Any


class TokenToMemoryAttention(nn.Module):
    """
    Token-to-Memory Attention Layer with real read/write memory.

    Behavior:
    - Tokens read from a per-layer memory bank via multi-head attention.
    - The read context is integrated into token representations via a gated residual.
    - The memory bank is updated (written) using a blended update controlled by
      self.blend_factor (0..1). Higher blend_factor favors existing memory.
    """

    def __init__(self, d_model=768, num_heads=12, memory_size=128, dropout=0.1, blend_factor=0.5):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.memory_size = memory_size
        self.head_dim = d_model // num_heads
        self.blend_factor = float(blend_factor)

        # Learnable memory bank (initialized small)
        self.memory_bank = nn.Parameter(torch.randn(memory_size, d_model) * 0.02)

        # Attention projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        # Memory gating and normalization
        self.memory_gate = nn.Parameter(torch.zeros(d_model))
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Memory update mechanism (for gates)
        self.memory_update_gate = nn.Linear(d_model * 2, d_model)
        self.memory_update_proj = nn.Linear(d_model, d_model)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, past_memory: Optional[torch.Tensor] = None):
        """
        hidden_states: [batch, seq_len, d_model]
        past_memory: either None or [batch, memory_size, d_model]

        Returns: (output_hidden_states, new_memory)
        - output_hidden_states: [batch, seq_len, d_model]
        - new_memory: [batch, memory_size, d_model]
        """
        batch_size, seq_len, d_model = hidden_states.shape

        device = hidden_states.device

        # Initialize or expand memory to batch
        if past_memory is None:
            # create batch replicated memory from the parameter bank
            memory = self.memory_bank.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        else:
            memory = past_memory.to(device)

        # -------- READ (token -> memory) --------
        # Project queries from tokens and keys/values from memory
        queries = self.q_proj(hidden_states)  # [B, S, D]
        keys = self.k_proj(memory)            # [B, M, D]
        values = self.v_proj(memory)          # [B, M, D]

        # Reshape for multi-head attention
        # -> [B, num_heads, S, head_dim]
        q = queries.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = keys.view(batch_size, self.memory_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = values.view(batch_size, self.memory_size, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention (tokens query memory slots)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, S, M]

        # If attention_mask is provided for tokens we keep it; memory slots are fully attendable.
        # Here attention_mask pertains to token positions, not memory, so we skip masking memory.
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Context from memory: [B, H, S, head_dim]
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        # Integrate memory context into tokens via gated residual + layer norm
        memory_output = self.out_proj(context)  # [B, S, D]
        gate = torch.sigmoid(self.memory_gate)  # [D]
        output = hidden_states + gate * memory_output
        output = self.layer_norm(output)

        # -------- WRITE (update memory using hidden_states) --------
        # Derive summary information from tokens to write to memory.
        # Use a projection so dimension matches d_model.
        # memory_update shape: [B, M, D]

        # Option A: use mean-pooled token representation then project
        token_summary = torch.mean(hidden_states, dim=1, keepdim=True)  # [B, 1, D]
        projected_summary = self.memory_update_proj(token_summary)     # [B, 1, D]
        memory_update = projected_summary.expand(-1, self.memory_size, -1)  # [B, M, D]

        # Compute an update gate per memory slot using combined features
        combined = torch.cat([memory, memory_update], dim=-1)  # [B, M, 2D]
        update_gate = torch.sigmoid(self.memory_update_gate(combined))  # [B, M, D]

        # Blend existing memory and new info. Use layer-level blend_factor to control inertia.
        # new_memory = blend_factor * memory + (1 - blend_factor) * (update_gate * memory_update + (1 - update_gate) * memory)
        # This formulation lets update_gate modulate how much to accept the projected summary per slot.
        bf = self.blend_factor
        write_candidate = update_gate * memory_update + (1.0 - update_gate) * memory
        new_memory = bf * memory + (1.0 - bf) * write_candidate

        return output, new_memory


class MemoryAugmentedModel(nn.Module):
    """
    Wrapper for pre-trained transformers with memory augmentation.

    New features in this updated version:
    - Accepts blend_factor and applies it to all memory modules.
    - Properly initializes per-session memory on first forward.
    - Reuses stored memory across calls when use_memory=True.
    """

    def __init__(self, base_model, memory_layers: List[int] = [6], memory_size: int = 128, d_model: int = 768, num_heads: int = 12, blend_factor: float = 0.5):
        super().__init__()
        self.base_model = base_model
        self.memory_layers = memory_layers
        self.memory_size = memory_size
        self.blend_factor = float(blend_factor)

        # Create memory modules. Keys in ModuleDict use string indices to match previous code.
        self.memory_modules = nn.ModuleDict()
        for layer_idx in memory_layers:
            self.memory_modules[str(layer_idx)] = TokenToMemoryAttention(
                d_model=d_model, num_heads=num_heads, memory_size=memory_size, blend_factor=self.blend_factor
            )

        # Memory state storage. Keys are integers (layer indices) -> tensors per batch.
        # Each memory state is expected to be [batch, memory_size, d_model].
        self.memory_states: Dict[int, torch.Tensor] = {}

    def forward(self, input_ids, attention_mask=None, use_memory: bool = True, **kwargs):
        # Get base model outputs. Many HF models return BaseModelOutput objects with last_hidden_state attr.
        base_outputs = self.base_model(input_ids, attention_mask=attention_mask, **kwargs)

        if not use_memory or not self.memory_layers:
            return base_outputs

        hidden_states = base_outputs.last_hidden_state

        # Loop over configured memory layers and apply token->memory attention.
        # This is a simplified insertion. In a proper integration you would hook inside specific transformer layers.
        for layer_idx in self.memory_layers:
            memory_module = self.memory_modules[str(layer_idx)]

            # Obtain past memory if present for this layer. Keys in memory_states are ints.
            past_memory = self.memory_states.get(layer_idx, None)

            # If no past_memory, memory_module will initialize from its parameter bank.
            output_hidden, new_memory = memory_module(hidden_states, attention_mask, past_memory)

            # Persist new_memory for future calls. Keep it on same device as model params.
            self.memory_states[layer_idx] = new_memory.detach()

            # Propagate hidden states to the next step
            hidden_states = output_hidden

        # Replace last_hidden_state with memory-augmented version
        base_outputs.last_hidden_state = hidden_states
        return base_outputs

    def reset_memory(self):
        """Reset all memory states"""
        self.memory_states = {}

    def get_memory_usage(self):
        """Get memory usage statistics"""
        total_params = sum(p.numel() for p in self.memory_modules.parameters())
        return {
            'memory_layers': self.memory_layers,
            'memory_size': self.memory_size,
            'total_memory_params': total_params,
            'active_memory_states': len(self.memory_states)
        }


# Example integration with HuggingFace
def load_memory_augmented_bert(model_name: str = "bert-base-uncased", memory_layers: List[int] = [6], memory_size: int = 128, blend_factor: float = 0.5):
    """
    Load a BERT model with memory augmentation

    Args:
        model_name: HuggingFace model name
        memory_layers: List of layer indices to add memory to
        memory_size: Number of memory slots per layer
        blend_factor: Memory inertia (0..1). 0 -> replace memory fully each call. 1 -> never update memory.

    Returns:
        Memory-augmented model and tokenizer
    """
    try:
        from transformers import AutoModel, AutoTokenizer

        # Load pre-trained model and tokenizer
        base_model = AutoModel.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Create memory-augmented version
        memory_model = MemoryAugmentedModel(
            base_model=base_model,
            memory_layers=memory_layers,
            memory_size=memory_size,
            blend_factor=blend_factor
        )

        return memory_model, tokenizer

    except ImportError:
        print("HuggingFace transformers not installed. Using simulated version.")
        return None, None


# Performance comparison function (unchanged semantics)
def compare_memory_models():
    configs = [
        {'memory_layers': [], 'memory_size': 0, 'name': 'Base Model'},
        {'memory_layers': [6], 'memory_size': 64, 'name': 'Single Layer (64)'},
        {'memory_layers': [6], 'memory_size': 128, 'name': 'Single Layer (128)'},
        {'memory_layers': [6, 9], 'memory_size': 64, 'name': 'Two Layer (64)'},
        {'memory_layers': [6, 9], 'memory_size': 128, 'name': 'Two Layer (128)'},
    ]

    results = []
    for config in configs:
        base_params = 110_000_000

        if config['memory_layers']:
            memory_params_per_layer = (
                config['memory_size'] * 768 +
                768 * 768 * 4 +
                768 * 2 * 768 +
                768 * 3
            )
            total_memory_params = memory_params_per_layer * len(config['memory_layers'])
        else:
            total_memory_params = 0

        total_params = base_params + total_memory_params
        memory_overhead = (total_memory_params / base_params) * 100 if base_params > 0 else 0

        results.append({
            'Configuration': config['name'],
            'Memory Layers': str(config['memory_layers']),
            'Memory Size': config['memory_size'],
            'Memory Parameters': f"{total_memory_params:,}",
            'Total Parameters': f"{total_params:,}",
            'Memory Overhead (%)': f"{memory_overhead:.2f}%"
        })

    return results
