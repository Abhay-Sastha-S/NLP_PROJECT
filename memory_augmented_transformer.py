
# Memory-Augmented Transformer Implementation
# Compatible with HuggingFace Transformers

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Tuple, Dict, List, Any

class TokenToMemoryAttention(nn.Module):
    """
    Token-to-Memory Attention Layer

    This layer allows input tokens to attend to a fixed-size memory bank,
    enabling the model to store and retrieve information across sequences
    without modifying the original transformer architecture.
    """

    def __init__(self, d_model=768, num_heads=12, memory_size=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.memory_size = memory_size
        self.head_dim = d_model // num_heads

        # Learnable memory bank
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

        # Memory update mechanism
        self.memory_update_gate = nn.Linear(d_model * 2, d_model)
        self.memory_update_proj = nn.Linear(d_model, d_model)

    def forward(self, hidden_states, attention_mask=None, past_memory=None):
        batch_size, seq_len, d_model = hidden_states.shape

        # Initialize or reuse memory
        if past_memory is None:
            memory = self.memory_bank.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            memory = past_memory

        # Multi-head attention: tokens attend to memory
        queries = self.q_proj(hidden_states)
        keys = self.k_proj(memory)
        values = self.v_proj(memory)

        # Reshape for multi-head attention
        queries = queries.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(batch_size, self.memory_size, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, self.memory_size, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attention_scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        # Apply attention and reshape
        context = torch.matmul(attention_probs, values)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        # Gate and combine with input
        memory_output = self.out_proj(context)
        gate = torch.sigmoid(self.memory_gate)
        output = hidden_states + gate * memory_output
        output = self.layer_norm(output)

        # Update memory (simplified)
        # In practice, this would use more sophisticated attention mechanisms
        memory_update = torch.mean(hidden_states, dim=1, keepdim=True)  # [batch, 1, d_model]
        memory_update = memory_update.expand(-1, self.memory_size, -1)  # [batch, mem_size, d_model]

        # Gated memory update
        combined = torch.cat([memory, memory_update], dim=-1)
        update_gate = torch.sigmoid(self.memory_update_gate(combined))
        new_memory = update_gate * memory + (1 - update_gate) * self.memory_update_proj(memory_update)

        return output, new_memory

class MemoryAugmentedModel(nn.Module):
    """
    Wrapper for pre-trained transformers with memory augmentation

    Usage:
        # Load base model
        base_model = AutoModel.from_pretrained("bert-base-uncased")

        # Add memory augmentation
        memory_model = MemoryAugmentedModel(
            base_model=base_model,
            memory_layers=[6],  # Add memory to layer 6
            memory_size=128     # 128 memory slots
        )

        # Use like normal model
        outputs = memory_model(input_ids, attention_mask)
    """

    def __init__(self, base_model, memory_layers=[6], memory_size=128, d_model=768, num_heads=12):
        super().__init__()
        self.base_model = base_model
        self.memory_layers = memory_layers
        self.memory_size = memory_size

        # Create memory layers
        self.memory_modules = nn.ModuleDict()
        for layer_idx in memory_layers:
            self.memory_modules[str(layer_idx)] = TokenToMemoryAttention(
                d_model=d_model, num_heads=num_heads, memory_size=memory_size
            )

        # Memory state storage
        self.memory_states = {}

    def forward(self, input_ids, attention_mask=None, use_memory=True, **kwargs):
        # This is a simplified example - real implementation would require
        # hooking into the transformer's forward pass at specific layers

        # Get base model outputs
        base_outputs = self.base_model(input_ids, attention_mask=attention_mask, **kwargs)

        if not use_memory or not self.memory_layers:
            return base_outputs

        # Apply memory augmentation (simplified)
        hidden_states = base_outputs.last_hidden_state

        for layer_idx in self.memory_layers:
            memory_module = self.memory_modules[str(layer_idx)]
            past_memory = self.memory_states.get(layer_idx, None)

            hidden_states, new_memory = memory_module(
                hidden_states, attention_mask, past_memory
            )

            self.memory_states[layer_idx] = new_memory

        # Update outputs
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
def load_memory_augmented_bert(model_name="bert-base-uncased", memory_layers=[6], memory_size=128):
    """
    Load a BERT model with memory augmentation

    Args:
        model_name: HuggingFace model name
        memory_layers: List of layer indices to add memory to
        memory_size: Number of memory slots per layer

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
            memory_size=memory_size
        )

        return memory_model, tokenizer

    except ImportError:
        print("HuggingFace transformers not installed. Using simulated version.")
        # Return None for demo purposes
        return None, None

# Performance comparison function
def compare_memory_models():
    """Compare different memory configurations"""

    configs = [
        {'memory_layers': [], 'memory_size': 0, 'name': 'Base Model'},
        {'memory_layers': [6], 'memory_size': 64, 'name': 'Single Layer (64)'},
        {'memory_layers': [6], 'memory_size': 128, 'name': 'Single Layer (128)'},
        {'memory_layers': [6, 9], 'memory_size': 64, 'name': 'Two Layer (64)'},
        {'memory_layers': [6, 9], 'memory_size': 128, 'name': 'Two Layer (128)'},
    ]

    results = []

    for config in configs:
        # Calculate parameters
        base_params = 110_000_000  # BERT-base approximate

        if config['memory_layers']:
            memory_params_per_layer = (
                config['memory_size'] * 768 +  # memory bank
                768 * 768 * 4 +  # q, k, v, out projections
                768 * 2 * 768 + # memory update
                768 * 3  # gates and norms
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
