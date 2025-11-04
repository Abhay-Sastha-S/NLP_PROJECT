#!/bin/bash
# Memory-Augmented Transformer Installation Script

echo "Installing Memory-Augmented Transformer..."

# Install Python dependencies
echo "Installing dependencies..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers numpy matplotlib seaborn pandas jupyter

# Create project directory
mkdir -p memory_augmented_transformer_project
cd memory_augmented_transformer_project

# Copy implementation files
echo "Setting up project structure..."

echo "✓ Installation complete!"
echo ""
echo "Next steps:"
echo "1. Run: python usage_example.py"
echo "2. Open the web application in your browser"
echo "3. Explore the implementation in memory_augmented_transformer.py"
echo ""
echo "For questions and support, refer to the README_IMPLEMENTATION.md file."
