
# Memory-Augmented Transformer Usage Example

# 1. Basic Usage
from memory_augmented_transformer import MemoryAugmentedModel, load_memory_augmented_bert

# Load pre-trained BERT with memory
model, tokenizer = load_memory_augmented_bert(
    model_name="bert-base-uncased",
    memory_layers=[6],  # Add memory to layer 6
    memory_size=128     # 128 memory slots
)

# Tokenize input
text = "The memory-augmented transformer can store information across sequences."
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

# Forward pass with memory
outputs = model(**inputs, use_memory=True)

# 2. Memory Persistence Example
# Process multiple sequences while maintaining memory
sequences = [
    "The cat sat on the mat.",
    "It was a sunny day.",
    "The cat enjoyed the warmth."
]

model.reset_memory()  # Start fresh

for i, text in enumerate(sequences):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    outputs = model(**inputs, use_memory=True)

    print(f"Sequence {i+1}: Memory states active = {len(model.memory_states)}")

    # The model now has memory of previous sequences
    # This can help with coreference resolution, context understanding, etc.

# 3. Memory Analysis
memory_stats = model.get_memory_usage()
print("Memory Usage:")
print(f"- Layers with memory: {memory_stats['memory_layers']}")
print(f"- Memory size per layer: {memory_stats['memory_size']}")
print(f"- Total memory parameters: {memory_stats['total_memory_params']:,}")
print(f"- Active memory states: {memory_stats['active_memory_states']}")

# 4. Comparison with Base Model
# The memory-augmented model can be used as a drop-in replacement
# for the original model, with additional memory capabilities

# Without memory (equivalent to base model)
outputs_base = model(**inputs, use_memory=False)

# With memory (enhanced capabilities)
outputs_memory = model(**inputs, use_memory=True)

# The outputs will have the same shape, but memory-enhanced 
# representations may be more context-aware
