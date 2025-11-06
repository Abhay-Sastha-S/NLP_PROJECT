// API Configuration
const API_BASE_URL = 'http://127.0.0.1:5000/api';
const SESSION_ID = 'demo-session-' + Date.now();

// Utility delay function (returns a Promise)
function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// Sample inputs and application data (for fallback/offline mode)
const sampleInputs = {
    "single_sentence": {
        name: "Single Sentence",
        text: "The memory-augmented transformer processes information efficiently with persistent context.",
        description: "Simple single sentence processing"
    },
    "multi_sentence": {
        name: "Multi-Sentence", 
        text: "John went to the store. He bought some milk. The store was very crowded today.",
        description: "Multiple related sentences with coreference"
    },
    "story_sequence": {
        name: "Story Sequence",
        text: "Alice loves reading science fiction. She particularly enjoys stories about space travel. Her favorite author writes about distant galaxies.",
        description: "Narrative with character and topic continuity"
    },
    "technical_text": {
        name: "Technical Text",
        text: "The neural network architecture consists of multiple layers. Each layer processes information hierarchically. The attention mechanism allows for dynamic focus.",
        description: "Technical content with concept relationships"
    },
    "conversation": {
        name: "Conversation",
        text: "What's the weather like today? It's quite sunny and warm. That sounds perfect for a walk in the park.",
        description: "Conversational exchange with context dependencies"
    }
};

const processingStages = [
    { stage: "Initializing model...", duration: 300, progress: 10 },
    { stage: "Tokenizing input...", duration: 400, progress: 25 },
    { stage: "Processing through transformer layers...", duration: 1000, progress: 50 },
    { stage: "Applying memory augmentation...", duration: 800, progress: 75 },
    { stage: "Updating memory states...", duration: 500, progress: 90 },
    { stage: "Finalizing output...", duration: 300, progress: 100 }
];

// Chart colors from design system
const chartColors = ['#1FB8CD', '#FFC185', '#B4413C', '#ECEBD5', '#5D878F', '#DB4545', '#D2BA4C'];

// Application State
let appState = {
    sequencesProcessed: 0,
    memoryState: [],
    currentSample: null,
    processingHistory: [],
    modelInitialized: false,
    apiAvailable: true
};

// DOM Elements
const tabButtons = document.querySelectorAll('.tab-btn');
const tabPanes = document.querySelectorAll('.tab-pane');
const themeToggle = document.getElementById('theme-toggle');
const themeIcon = document.getElementById('theme-icon');
const memorySizeSlider = document.getElementById('memory-size');
const memoryLayersSlider = document.getElementById('memory-layers');
const blendFactorSlider = document.getElementById('blend-factor');
const memorySizeValue = document.getElementById('memory-size-value');
const memoryLayersValue = document.getElementById('memory-layers-value');
const blendFactorValue = document.getElementById('blend-factor-value');
const processBtn = document.getElementById('process-btn');
const processNextBtn = document.getElementById('process-next-btn');
const resetMemoryBtn = document.getElementById('reset-memory-btn');
const exportResultsBtn = document.getElementById('export-results-btn');
const demoResults = document.getElementById('demo-results');
const comparisonTableBody = document.getElementById('comparison-table-body');
const processingPanel = document.getElementById('processing-panel');
const progressFill = document.getElementById('progress-fill');
const processingStage = document.getElementById('processing-stage');

// Sample input elements
const sampleDropdown = document.getElementById('sample-dropdown');
const loadSampleBtn = document.getElementById('load-sample-btn');
const useCustomBtn = document.getElementById('use-custom-btn');
const inputText = document.getElementById('input-text');

// Memory visualization elements
const memorySlots = document.getElementById('memory-slots');
const sequencesProcessedSpan = document.getElementById('sequences-processed');
const activeSlotsSpan = document.getElementById('active-slots');

// Results elements
const comparisonTabs = document.querySelectorAll('.comparison-tab');
const outputBoxes = document.querySelectorAll('.output-box');

// API Functions
async function initializeModel() {
    try {
        const memorySize = parseInt(memorySizeSlider.value);
        const memoryLayers = parseInt(memoryLayersSlider.value);
        
        showNotification('Initializing model...', 'info');
        
        const response = await fetch(`${API_BASE_URL}/initialize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: SESSION_ID,
                memory_size: memorySize,
                memory_layers: Array.from({length: memoryLayers}, (_, i) => 6 + i * 3)
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            appState.modelInitialized = true;
            appState.apiAvailable = true;
            showNotification('Model initialized successfully!', 'success');
            console.log('Model stats:', data.memory_stats);
        } else {
            throw new Error(data.error || 'Failed to initialize model');
        }
    } catch (error) {
        console.error('Failed to initialize model:', error);
        appState.apiAvailable = false;
        showNotification('API not available. Using demo mode.', 'warning');
    }
}

async function processWithAPI(text) {
    try {
        const response = await fetch(`${API_BASE_URL}/process`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: SESSION_ID,
                text: text,
                use_memory: true
            })
        });
        
        const data = await response.json();
        
        if (!data.success) {
            throw new Error(data.error || 'Processing failed');
        }
        
        return data;
    } catch (error) {
        console.error('API processing error:', error);
        throw error;
    }
}

async function resetMemoryAPI() {
    try {
        const response = await fetch(`${API_BASE_URL}/reset`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: SESSION_ID
            })
        });
        
        const data = await response.json();
        return data.success;
    } catch (error) {
        console.error('API reset error:', error);
        return false;
    }
}

// Initialize application
document.addEventListener('DOMContentLoaded', function() {
    initializeTabs();
    initializeTheme();
    initializeSliders();
    initializeSampleInputs();
    initializeDemo();
    initializeComparison();
    initializeMemoryVisualization();
    populateComparisonTable();
    
    // Check API availability and initialize model
    checkAPIHealth();
});

async function checkAPIHealth() {
    try {
        console.log('Checking API health...');
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        console.log('API health response:', data);
        
        if (data.status === 'healthy') {
            appState.apiAvailable = true;
            console.log('API is healthy, initializing model...');
            showNotification('Connected to model API', 'success');
            // Auto-initialize model
            await initializeModel();
        }
    } catch (error) {
        console.error('API health check failed:', error);
        appState.apiAvailable = false;
        showNotification('Running in demo mode (API not available)', 'info');
    }
}

// Tab Navigation
function initializeTabs() {
    tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            const targetTab = button.getAttribute('data-tab');
            switchTab(targetTab);
        });
    });
}

function switchTab(targetTab) {
    tabButtons.forEach(btn => btn.classList.remove('active'));
    tabPanes.forEach(pane => pane.classList.remove('active'));
    
    const targetButton = document.querySelector(`[data-tab="${targetTab}"]`);
    const targetPane = document.getElementById(targetTab);
    
    if (targetButton && targetPane) {
        targetButton.classList.add('active');
        targetPane.classList.add('active');
        
        if (targetTab === 'comparison') {
            setTimeout(() => initializeChart(), 100);
        }
    }
}

// Theme Toggle
function initializeTheme() {
    const currentTheme = localStorage.getItem('theme') || 'light';
    document.documentElement.setAttribute('data-color-scheme', currentTheme);
    updateThemeIcon(currentTheme);
    
    themeToggle.addEventListener('click', toggleTheme);
}

function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute('data-color-scheme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    
    document.documentElement.setAttribute('data-color-scheme', newTheme);
    localStorage.setItem('theme', newTheme);
    updateThemeIcon(newTheme);
}

function updateThemeIcon(theme) {
    themeIcon.textContent = theme === 'dark' ? '☀️' : '🌙';
}

// Slider Controls
function initializeSliders() {
    memorySizeSlider.addEventListener('input', (e) => {
        memorySizeValue.textContent = e.target.value;
        updateMemoryVisualization();
    });
    
    memoryLayersSlider.addEventListener('input', (e) => {
        memoryLayersValue.textContent = e.target.value;
    });
    
    blendFactorSlider.addEventListener('input', (e) => {
        blendFactorValue.textContent = parseFloat(e.target.value).toFixed(1);
    });
    
    // Reinitialize model when configuration changes
    [memorySizeSlider, memoryLayersSlider].forEach(slider => {
        slider.addEventListener('change', async () => {
            if (appState.apiAvailable && appState.modelInitialized) {
                await initializeModel();
            }
        });
    });
}

// Sample Input Handling
function initializeSampleInputs() {
    sampleDropdown.addEventListener('change', (e) => {
        const selectedValue = e.target.value;
        loadSampleBtn.disabled = !selectedValue;
        if (selectedValue) {
            appState.currentSample = selectedValue;
        }
    });
    
    loadSampleBtn.addEventListener('click', loadSample);
    useCustomBtn.addEventListener('click', useCustomInput);
}

function loadSample() {
    if (appState.currentSample && sampleInputs[appState.currentSample]) {
        const sample = sampleInputs[appState.currentSample];
        inputText.value = sample.text;
        inputText.focus();
        
        showNotification(`Loaded: ${sample.name}`, 'success');
    }
}

function useCustomInput() {
    sampleDropdown.value = '';
    loadSampleBtn.disabled = true;
    appState.currentSample = null;
    inputText.focus();
    showNotification('Ready for custom input', 'info');
}

// Memory Visualization
function initializeMemoryVisualization() {
    updateMemoryVisualization();
    updateMemoryStats();
}

function updateMemoryVisualization() {
    const memorySize = parseInt(memorySizeSlider.value);
    const slotsToShow = Math.min(32, memorySize);
    
    memorySlots.innerHTML = '';
    
    for (let i = 0; i < slotsToShow; i++) {
        const slot = document.createElement('div');
        slot.className = 'memory-slot inactive';
        slot.textContent = i + 1;
        slot.title = `Memory Slot ${i + 1}`;
        memorySlots.appendChild(slot);
    }
    
    applyMemoryState();
}

function applyMemoryState() {
    const slots = memorySlots.querySelectorAll('.memory-slot');
    slots.forEach((slot, index) => {
        const state = appState.memoryState[index] || 'inactive';
        slot.className = `memory-slot ${state}`;
    });
}

function updateMemoryStats() {
    sequencesProcessedSpan.textContent = appState.sequencesProcessed;
    const activeCount = appState.memoryState.filter(state => state !== 'inactive').length;
    activeSlotsSpan.textContent = activeCount;
}

// Interactive Demo
function initializeDemo() {
    processBtn.addEventListener('click', processSequence);
    processNextBtn.addEventListener('click', processNextSequence);
    resetMemoryBtn.addEventListener('click', resetMemory);
    exportResultsBtn.addEventListener('click', exportResults);
    
    comparisonTabs.forEach(tab => {
        tab.addEventListener('click', (e) => {
            const outputType = e.target.getAttribute('data-output');
            switchOutputTab(outputType);
        });
    });
}

async function processSequence() {
    const text = inputText.value.trim();
    if (!text) {
        showNotification('Please enter some text to process', 'error');
        return;
    }
    
    await startProcessing(text, false);
}

async function processNextSequence() {
    const text = inputText.value.trim();
    if (!text) {
        showNotification('Please enter text for the next sequence', 'error');
        return;
    }
    
    await startProcessing(text, true);
}

async function resetMemory() {
    if (appState.apiAvailable && appState.modelInitialized) {
        const success = await resetMemoryAPI();
        if (!success) {
            showNotification('Failed to reset memory via API', 'error');
            return;
        }
    }
    
    appState.sequencesProcessed = 0;
    appState.memoryState = [];
    appState.processingHistory = [];
    
    updateMemoryVisualization();
    updateMemoryStats();
    
    processNextBtn.style.display = 'none';
    resetMemoryBtn.style.display = 'none';
    demoResults.style.display = 'none';
    
    showNotification('Memory state reset', 'info');
}

async function startProcessing(text, isNextSequence = false) {
    // Disable controls
    processBtn.disabled = true;
    processNextBtn.disabled = true;
    resetMemoryBtn.disabled = true;
    
    // Show processing panel
    processingPanel.style.display = 'block';
    
    try {
        // Run through processing stages with visual feedback
        for (let i = 0; i < processingStages.length; i++) {
            const stage = processingStages[i];
            processingStage.textContent = stage.stage;
            progressFill.style.width = `${stage.progress}%`;
            await delay(stage.duration);
        }
        
        let results;
        
        // Try API first if available
        if (appState.apiAvailable && appState.modelInitialized) {
            try {
                results = await processWithAPI(text);
                
                // Update memory state from API response
                if (results.memoryState) {
                    appState.memoryState = results.memoryState;
                    applyMemoryState();
                }
                
                if (results.sequencesProcessed !== undefined) {
                    appState.sequencesProcessed = results.sequencesProcessed;
                }
                
            } catch (apiError) {
                console.error('API processing failed, falling back to demo mode:', apiError);
                showNotification('API error, using demo mode', 'warning');
                results = simulateDemoProcessing(text, isNextSequence);
            }
        } else {
            // Use demo mode
            results = simulateDemoProcessing(text, isNextSequence);
        }
        
        // Store in history
        appState.processingHistory.push({
            text,
            results,
            timestamp: Date.now()
        });
        
        displayResults(results);
        updateMemoryStats();
        
        // Show next sequence and reset buttons
        processNextBtn.style.display = 'block';
        resetMemoryBtn.style.display = 'block';
        
        showNotification('Processing completed successfully!', 'success');
        
    } catch (error) {
        console.error('Processing error:', error);
        showNotification(`Processing failed: ${error.message}`, 'error');
    } finally {
        // Hide processing panel and re-enable controls
        processingPanel.style.display = 'none';
        processBtn.disabled = false;
        processNextBtn.disabled = false;
        resetMemoryBtn.disabled = false;
    }
}

function simulateDemoProcessing(text, isNextSequence) {
    // Fallback demo mode (original simulation logic)
    const memorySize = parseInt(memorySizeSlider.value);
    const memoryLayers = parseInt(memoryLayersSlider.value);
    const wordCount = text.split(/\s+/).length;
    
    // Simulate memory updates
    const slotsToUpdate = Math.min(32, memorySize);
    const updateCount = Math.floor(slotsToUpdate * 0.4);
    
    for (let i = 0; i < updateCount; i++) {
        const slotIndex = Math.floor(Math.random() * slotsToUpdate);
        const intensity = Math.random();
        
        if (intensity > 0.8) {
            appState.memoryState[slotIndex] = 'highly-active';
        } else if (intensity > 0.4) {
            appState.memoryState[slotIndex] = 'active';
        } else {
            appState.memoryState[slotIndex] = 'inactive';
        }
    }
    
    applyMemoryState();
    appState.sequencesProcessed++;
    
    const memoryUsage = Math.min(95, 30 + (memorySize / 256 * 50) + (memoryLayers * 15) + (isNextSequence ? 10 : 0));
    const processingTime = Math.round(50 + (wordCount * 2) + (memorySize * 0.1) + (memoryLayers * 10));
    const baseParams = 110000000;
    const paramCount = Math.round(baseParams + (memorySize * memoryLayers * 768 * 3));
    const memorySlotsUsed = Math.floor(memorySize * 0.4) + (isNextSequence ? Math.floor(Math.random() * 10) : 0);
    const contextSimilarity = isNextSequence ? Math.min(0.95, appState.sequencesProcessed * 0.15) : 0.0;
    
    return {
        memoryUsage: memoryUsage.toFixed(1),
        processingTime: processingTime,
        paramCount: formatParamCount(paramCount),
        contextSimilarity: contextSimilarity.toFixed(2),
        originalOutput: `Processed ${wordCount} tokens using standard transformer attention. Local context maintained within sequence boundaries.`,
        memoryEnhancedOutput: `Enhanced processing with memory augmentation across ${memoryLayers} layer(s). Utilizing ${memorySlotsUsed} memory slots. Cross-sequence context preserved.${isNextSequence ? ' Building on previous sequences.' : ''}`,
        attentionScores: [0.89, 0.76, 0.92, 0.68].map(s => s + (Math.random() * 0.1 - 0.05)),
        memorySlotsUsed: memorySlotsUsed
    };
}

function displayResults(results) {
    // Update stats
    document.getElementById('memory-usage').textContent = results.memoryUsage + '%';
    document.getElementById('processing-time').textContent = results.processingTime + 'ms';
    document.getElementById('param-count').textContent = results.paramCount;
    document.getElementById('context-similarity').textContent = results.contextSimilarity;
    
    // Update outputs
    document.getElementById('memory-output').textContent = results.memoryEnhancedOutput;
    document.getElementById('original-output').textContent = results.originalOutput;
    
    // Update attention visualization
    displayAttentionScores(results.attentionScores);
    
    // Update memory bank display
    displayMemoryBanks(results.memorySlotsUsed);
    
    // Show results
    demoResults.style.display = 'block';
    demoResults.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function displayAttentionScores(scores) {
    const attentionViz = document.getElementById('attention-viz');
    attentionViz.innerHTML = '';
    
    const tokens = ['memory', 'context', 'attention', 'sequence'];
    
    scores.forEach((score, index) => {
        const scoreDiv = document.createElement('div');
        scoreDiv.className = 'attention-score';
        
        scoreDiv.innerHTML = `
            <span class="token">${tokens[index] || `token_${index + 1}`}</span>
            <div class="attention-bar">
                <div class="attention-fill" style="width: ${score * 100}%"></div>
            </div>
            <span class="score">${score.toFixed(3)}</span>
        `;
        
        attentionViz.appendChild(scoreDiv);
    });
}

function displayMemoryBanks(slotsUsed) {
    const memoryBankDisplay = document.getElementById('memory-bank-display');
    memoryBankDisplay.innerHTML = '';
    
    const bankTypes = [
        { name: 'Context Memory', content: 'Character references, entities', active: slotsUsed > 20 },
        { name: 'Temporal Memory', content: 'Sequence order, time relations', active: slotsUsed > 30 },
        { name: 'Semantic Memory', content: 'Concept relationships', active: slotsUsed > 10 },
        { name: 'Syntactic Memory', content: 'Grammatical patterns', active: slotsUsed > 15 }
    ];
    
    bankTypes.forEach(bank => {
        const bankDiv = document.createElement('div');
        bankDiv.className = 'memory-bank';
        
        bankDiv.innerHTML = `
            <h5>${bank.name}</h5>
            <div class="memory-content">${bank.content}</div>
            <div class="memory-status ${bank.active ? 'active' : 'inactive'}">
                ${bank.active ? 'Active' : 'Inactive'}
            </div>
        `;
        
        memoryBankDisplay.appendChild(bankDiv);
    });
}

function switchOutputTab(outputType) {
    comparisonTabs.forEach(tab => tab.classList.remove('active'));
    outputBoxes.forEach(box => box.classList.remove('active'));
    
    const activeTab = document.querySelector(`[data-output="${outputType}"]`);
    const activeBox = document.getElementById(`${outputType}-output`);
    
    if (activeTab && activeBox) {
        activeTab.classList.add('active');
        activeBox.classList.add('active');
    }
}

async function exportResults() {
    if (appState.apiAvailable && appState.modelInitialized) {
        try {
            const response = await fetch(`${API_BASE_URL}/export`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: SESSION_ID })
            });
            
            const result = await response.json();
            if (result.success) {
                downloadJSON(result.data, `memory-transformer-results-${Date.now()}.json`);
                showNotification('Results exported successfully!', 'success');
                return;
            }
        } catch (error) {
            console.error('API export failed:', error);
        }
    }
    
    // Fallback to local export
    const results = {
        timestamp: new Date().toISOString(),
        configuration: {
            memorySize: parseInt(memorySizeSlider.value),
            memoryLayers: parseInt(memoryLayersSlider.value),
            blendFactor: parseFloat(blendFactorSlider.value)
        },
        processingHistory: appState.processingHistory,
        memoryState: appState.memoryState
    };
    
    downloadJSON(results, `memory-transformer-results-${Date.now()}.json`);
    showNotification('Results exported successfully!', 'success');
}

function downloadJSON(data, filename) {
    const dataStr = JSON.stringify(data, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);
    
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    
    URL.revokeObjectURL(url);
}

// Model Comparison (unchanged)
function initializeComparison() {
    // Chart will be initialized when tab is opened
}

function initializeChart() {
    const memoryConfigs = [
        {name: "Base Model", layers: 0, memory_size: 0, params: 110000000, overhead: 0.0},
        {name: "Single Layer (64)", layers: 1, memory_size: 64, params: 112409984, overhead: 2.19},
        {name: "Single Layer (128)", layers: 1, memory_size: 128, params: 112458624, overhead: 2.24},
        {name: "Two Layer (64)", layers: 2, memory_size: 64, params: 114819968, overhead: 4.38},
        {name: "Two Layer (128)", layers: 2, memory_size: 128, params: 114917248, overhead: 4.47},
        {name: "Multi Layer (64)", layers: 3, memory_size: 64, params: 117229952, overhead: 6.57},
        {name: "Multi Layer (128)", layers: 3, memory_size: 128, params: 117375872, overhead: 6.71}
    ];
    
    const ctx = document.getElementById('overhead-chart');
    if (!ctx || ctx.chartInstance) return;
    
    const chart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: memoryConfigs.slice(1).map(config => config.name),
            datasets: [{
                label: 'Memory Overhead (%)',
                data: memoryConfigs.slice(1).map(config => config.overhead),
                backgroundColor: chartColors.slice(0, 6),
                borderColor: chartColors.slice(0, 6).map(color => color + '80'),
                borderWidth: 1,
                borderRadius: 4,
                borderSkipped: false,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: 'Memory-Augmented Transformer: Memory Overhead Comparison',
                    font: { size: 16, weight: 'bold' },
                    padding: 20
                },
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    titleColor: '#fff',
                    bodyColor: '#fff',
                    borderColor: '#333',
                    borderWidth: 1,
                    cornerRadius: 8,
                    callbacks: {
                        label: function(context) {
                            return `Overhead: ${context.parsed.y}%`;
                        },
                        afterLabel: function(context) {
                            const config = memoryConfigs[context.dataIndex + 1];
                            return [
                                `Layers: ${config.layers}`,
                                `Memory Size: ${config.memory_size}`,
                                `Parameters: ${formatParamCount(config.params)}`
                            ];
                        }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 8,
                    title: {
                        display: true,
                        text: 'Overhead Percentage (%)',
                        font: { size: 12, weight: 'bold' }
                    },
                    grid: { color: 'rgba(0, 0, 0, 0.1)' }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Memory Configuration',
                        font: { size: 12, weight: 'bold' }
                    },
                    ticks: { maxRotation: 45, minRotation: 0 },
                    grid: { display: false }
                }
            },
            animation: { duration: 1000, easing: 'easeOutQuart' }
        }
    });
    
    ctx.chartInstance = chart;
}

function populateComparisonTable() {
    const memoryConfigs = [
        {name: "Base Model", layers: 0, memory_size: 0, params: 110000000, overhead: 0.0},
        {name: "Single Layer (64)", layers: 1, memory_size: 64, params: 112409984, overhead: 2.19},
        {name: "Single Layer (128)", layers: 1, memory_size: 128, params: 112458624, overhead: 2.24},
        {name: "Two Layer (64)", layers: 2, memory_size: 64, params: 114819968, overhead: 4.38},
        {name: "Two Layer (128)", layers: 2, memory_size: 128, params: 114917248, overhead: 4.47},
        {name: "Multi Layer (64)", layers: 3, memory_size: 64, params: 117229952, overhead: 6.57},
        {name: "Multi Layer (128)", layers: 3, memory_size: 128, params: 117375872, overhead: 6.71}
    ];
    
    if (!comparisonTableBody) return;
    
    comparisonTableBody.innerHTML = '';
    
    memoryConfigs.forEach(config => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td><strong>${config.name}</strong></td>
            <td>${config.layers}</td>
            <td>${config.memory_size || '-'}</td>
            <td>${formatParamCount(config.params)}</td>
            <td>${config.overhead.toFixed(2)}%</td>
        `;
        comparisonTableBody.appendChild(row);
    });
}

// Utility Functions
function formatParamCount(count) {
    if (count >= 1000000000) {
        return (count / 1000000000).toFixed(1) + 'B';
    } else if (count >= 1000000) {
        return (count / 1000000).toFixed(1) + 'M';
    } else if (count >= 1000) {
        return (count / 1000).toFixed(1) + 'K';
    }
    return count.toString();
}   

// Simple fallback notification function
function showNotification(message, type = 'info') {
    const colors = { info: '#2196F3', success: '#4CAF50', warning: '#FFC107', error: '#F44336' };
    const color = colors[type] || '#2196F3';
    console.log(`[${type.toUpperCase()}] ${message}`);
    
    const notice = document.createElement('div');
    notice.textContent = message;
    notice.style.cssText = `
        position: fixed; bottom: 20px; right: 20px;
        background: ${color}; color: white;
        padding: 10px 15px; border-radius: 5px;
        font-family: sans-serif; z-index: 9999;
    `;
    document.body.appendChild(notice);
    setTimeout(() => notice.remove(), 3000);
}
