# Memory-Augmented Transformer - Interactive Demo Setup

This guide will help you set up the interactive web demo that connects to the actual memory-augmented transformer model.

## Architecture Overview

The demo consists of two parts:
1. **Backend API Server** (Python/Flask) - Runs the actual transformer model
2. **Frontend Web Interface** (HTML/CSS/JS) - Interactive UI for controlling and visualizing the model

## Prerequisites

```bash
# Python 3.8+
python --version

# pip (Python package manager)
pip --version
```

## Installation Steps

### 1. Install Python Dependencies

```bash
# Install required packages
pip install torch transformers numpy flask flask-cors

# Or use requirements.txt if provided
pip install -r requirements.txt
```

### 2. Verify Model Implementation

Run the test script to ensure everything is working:

```bash
python basic_test.py
```

You should see:
```
✅ All tests passed! The implementation is working correctly.
```

### 3. Start the API Server

```bash
python api_server.py
```

You should see:
```
======================================================================
Memory-Augmented Transformer API Server
======================================================================

Starting server on http://localhost:5000

Available endpoints:
  POST /api/initialize - Initialize model session
  POST /api/process    - Process text sequence
  POST /api/reset      - Reset memory state
  POST /api/export     - Export processing history
  GET  /api/health     - Health check
```

### 4. Open the Web Interface

Open `index.html` in your web browser:

```bash
# Option 1: Simple Python HTTP server
python -m http.server 8000

# Then open: http://localhost:8000

# Option 2: Direct file open
# Open index.html directly in your browser
```

## Usage

### Basic Workflow

1. **Initialize Model**: The model auto-initializes when you open the page
2. **Configure Memory**: Adjust memory size and layers using the sliders
3. **Enter Text**: Type or load a sample text sequence
4. **Process**: Click "Process Sequence" to run the model
5. **View Results**: See memory usage, attention scores, and outputs
6. **Process More**: Use "Process Next Sequence" to build contextual memory
7. **Reset**: Clear memory state to start fresh

### Configuration Options

- **Memory Size** (32-256): Number of memory slots per layer
  - Larger = more context retention
  - Trade-off: increased parameters
  
- **Memory Layers** (1-3): Number of transformer layers with memory
  - More layers = deeper memory integration
  - Trade-off: more computation
  
- **Blend Factor** (0.1-0.9): How much to blend memory with original output
  - Higher = stronger memory influence

### Sample Inputs

The demo includes several pre-configured samples:
- **Single Sentence**: Basic processing test
- **Multi-Sentence**: Tests coreference resolution
- **Story Sequence**: Narrative with character continuity
- **Technical Text**: Concept relationships
- **Conversation**: Context-dependent dialogue

## API Endpoints

### Initialize Model
```bash
curl -X POST http://localhost:5000/api/initialize \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-123",
    "memory_size": 128,
    "memory_layers": [6, 9]
  }'
```

### Process Text
```bash
curl -X POST http://localhost:5000/api/process \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-123",
    "text": "The memory-augmented transformer can remember.",
    "use_memory": true
  }'
```

### Reset Memory
```bash
curl -X POST http://localhost:5000/api/reset \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-123"}'
```

### Health Check
```bash
curl http://localhost:5000/api/health
```

## Features

### Real-Time Processing
- Live model inference with actual BERT backbone
- Real memory state updates from the model
- Accurate attention score visualization

### Memory Visualization
- 32-slot memory grid showing active/inactive states
- Color-coded intensity (inactive → active → highly-active)
- Real-time updates as sequences are processed

### Performance Metrics
- **Memory Usage**: Actual memory utilization percentage
- **Processing Time**: Real inference latency
- **Parameters**: Total model parameter count
- **Context Similarity**: Cross-sequence coherence measure

### Output Comparison
- **Memory-Enhanced**: Output with memory augmentation
- **Original Output**: Baseline transformer output
- **Attention Scores**: Token-to-memory attention weights

## Troubleshooting

### API Not Available
If you see "Running in demo mode (API not available)":
- Ensure the API server is running (`python api_server.py`)
- Check that port 5000 is not blocked
- Verify Flask and Flask-CORS are installed

### Model Loading Errors
If initialization fails:
```bash
# Check if transformers is installed
pip show transformers

# Reinstall if needed
pip install --upgrade transformers
```

### Memory Errors (Out of Memory)
If you get OOM errors:
- Reduce memory size (try 64 instead of 128)
- Use fewer memory layers (1 instead of 2-3)
- Close other applications
- Consider using a smaller base model

### CORS Errors
If the frontend can't connect to the API:
- Ensure Flask-CORS is installed: `pip install flask-cors`
- Check browser console for specific CORS errors
- Try accessing directly: `http://localhost:5000/api/health`

## Demo Mode vs Live Mode

### Demo Mode (Offline)
- Frontend works without backend
- Simulated processing and results
- Good for UI testing
- Activated when API is unavailable

### Live Mode (Connected to API)
- Real model inference
- Actual memory states
- Accurate metrics
- Full functionality
- Shows "Connected to model API" notification

## Advanced Configuration

### Custom Model
To use a different base model:

```python
# In api_server.py, modify initialize_model()
model_name = 'roberta-base'  # or 'bert-large-uncased', etc.
```

### Memory Layer Selection
Different layers capture different information:
- **Early layers (3-5)**: Surface patterns, syntax
- **Middle layers (6-8)**: Semantic relationships
- **Late layers (9-11)**: High-level context

### Performance Tuning
For faster processing:
```python
# Use CPU with fewer threads
torch.set_num_threads(2)

# Or use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

## File Structure

```
├── index.html                          # Main web interface
├── style.css                           # Styling and theme
├── app.js                              # Frontend logic with API integration
├── api_server.py                       # Flask backend server
├── memory_augmented_transformer.py     # Core model implementation
├── basic_test.py                       # Test suite
├── usage_example.py                    # Usage examples
└── README.md                           # This file
```

## Development

### Making Changes

**Backend changes:**
1. Modify `api_server.py` or `memory_augmented_transformer.py`
2. Restart the API server
3. Refresh the frontend

**Frontend changes:**
1. Modify `index.html`, `style.css`, or `app.js`
2. Refresh the browser (Ctrl+R or Cmd+R)

### Adding New Features

**New API endpoint:**
```python
@app.route('/api/my-endpoint', methods=['POST'])
def my_endpoint():
    # Your logic here
    return jsonify({'success': True})
```

**New frontend feature:**
```javascript
async function myFeature() {
    const response = await fetch(`${API_BASE_URL}/my-endpoint`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ data: 'example' })
    });
    const result = await response.json();
    // Handle result
}
```

## Performance Expectations

### Typical Performance (BERT-base on CPU)
- Initialization: 2-5 seconds
- Single sequence processing: 100-500ms
- Memory overhead: 2-7% parameters
- Memory update: <50ms

### With GPU
- Initialization: 1-2 seconds
- Single sequence: 20-100ms
- Batch processing: Significantly faster

## License & Citation

This implementation is for educational and research purposes. If you use this code, please cite:

```bibtex
@software{memory_augmented_transformer,
  title={Memory-Augmented Transformer: Token-to-Memory Architecture},
  year={2024},
  note={Interactive demonstration with web interface}
}
```

## Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review the console logs (browser DevTools)
3. Check the API server logs
4. Verify all dependencies are installed

## Next Steps

- Experiment with different memory configurations
- Try processing longer sequences
- Compare outputs with and without memory
- Test on your own text data
- Explore the model internals in `memory_augmented_transformer.py`

Happy experimenting! 🚀