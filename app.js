// Sample inputs and application data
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
    { stage: "Initializing model...", duration: 500, progress: 10 },
    { stage: "Tokenizing input...", duration: 800, progress: 25 },
    { stage: "Processing layers 1-5...", duration: 1000, progress: 40 },
    { stage: "Applying memory augmentation...", duration: 1200, progress: 65 },
    { stage: "Updating memory states...", duration: 800, progress: 80 },
    { stage: "Generating final output...", duration: 600, progress: 100 }
];

const sampleOutputs = {
    "single_sentence": {
        original: "Standard transformer output with local attention patterns and basic token relationships.",
        memory_enhanced: "Enhanced output incorporating persistent memory context with improved coherence and contextual understanding.",
        memory_slots_used: 15,
        attention_scores: [0.89, 0.76, 0.92, 0.68],
        context_similarity: 0.0
    },
    "multi_sentence": {
        original: "Individual sentence processing without cross-sentence context or coreference resolution.",
        memory_enhanced: "Coherent multi-sentence understanding with coreference resolution and enhanced contextual linking between sentences.",
        memory_slots_used: 28,
        attention_scores: [0.94, 0.88, 0.91],
        context_similarity: 0.73
    },
    "story_sequence": {
        original: "Sentence-by-sentence processing with limited narrative coherence and character tracking.",
        memory_enhanced: "Full narrative understanding with character and plot continuity maintained across the sequence through memory persistence.",
        memory_slots_used: 42,
        attention_scores: [0.96, 0.92, 0.89, 0.85],
        context_similarity: 0.87
    }
};

const memoryConfigs = [
    {name: "Base Model", layers: 0, memory_size: 0, params: 110000000, overhead: 0.0},
    {name: "Single Layer (64)", layers: 1, memory_size: 64, params: 112409984, overhead: 2.19},
    {name: "Single Layer (128)", layers: 1, memory_size: 128, params: 112458624, overhead: 2.24},
    {name: "Two Layer (64)", layers: 2, memory_size: 64, params: 114819968, overhead: 4.38},
    {name: "Two Layer (128)", layers: 2, memory_size: 128, params: 114917248, overhead: 4.47},
    {name: "Multi Layer (64)", layers: 3, memory_size: 64, params: 117229952, overhead: 6.57},
    {name: "Multi Layer (128)", layers: 3, memory_size: 128, params: 117375872, overhead: 6.71}
];

// Chart colors from design system
const chartColors = ['#1FB8CD', '#FFC185', '#B4413C', '#ECEBD5', '#5D878F', '#DB4545', '#D2BA4C'];

// Application State
let appState = {
    sequencesProcessed: 0,
    memoryState: [],
    currentSample: null,
    processingHistory: []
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
});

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
        
        // Show sample loaded feedback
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
    const slotsToShow = Math.min(32, memorySize); // Show up to 32 slots visually
    
    memorySlots.innerHTML = '';
    
    for (let i = 0; i < slotsToShow; i++) {
        const slot = document.createElement('div');
        slot.className = 'memory-slot inactive';
        slot.textContent = i + 1;
        slot.title = `Memory Slot ${i + 1}`;
        memorySlots.appendChild(slot);
    }
    
    // Apply current memory state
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
    
    // Initialize comparison tabs
    comparisonTabs.forEach(tab => {
        tab.addEventListener('click', (e) => {
            const outputType = e.target.getAttribute('data-output');
            switchOutputTab(outputType);
        });
    });
}

function processSequence() {
    const text = inputText.value.trim();
    if (!text) {
        showNotification('Please enter some text to process', 'error');
        return;
    }
    
    const memorySize = parseInt(memorySizeSlider.value);
    const memoryLayers = parseInt(memoryLayersSlider.value);
    const blendFactor = parseFloat(blendFactorSlider.value);
    
    startProcessing(text, memorySize, memoryLayers, blendFactor);
}

function processNextSequence() {
    const text = inputText.value.trim();
    if (!text) {
        showNotification('Please enter text for the next sequence', 'error');
        return;
    }
    
    const memorySize = parseInt(memorySizeSlider.value);
    const memoryLayers = parseInt(memoryLayersSlider.value);
    const blendFactor = parseFloat(blendFactorSlider.value);
    
    startProcessing(text, memorySize, memoryLayers, blendFactor, true);
}

function resetMemory() {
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

async function startProcessing(text, memorySize, memoryLayers, blendFactor, isNextSequence = false) {
    // Disable controls
    processBtn.disabled = true;
    processNextBtn.disabled = true;
    resetMemoryBtn.disabled = true;
    
    // Show processing panel
    processingPanel.style.display = 'block';
    
    try {
        // Run through processing stages
        for (let i = 0; i < processingStages.length; i++) {
            const stage = processingStages[i];
            processingStage.textContent = stage.stage;
            progressFill.style.width = `${stage.progress}%`;
            
            // Simulate memory state updates during processing
            if (i === 3) { // Memory augmentation stage
                simulateMemoryUpdates(memorySize);
            }
            
            await delay(stage.duration);
        }
        
        // Generate results
        const results = simulateProcessing(text, memorySize, memoryLayers, blendFactor, isNextSequence);
        
        // Update application state
        appState.sequencesProcessed++;
        appState.processingHistory.push({
            text,
            memorySize,
            memoryLayers,
            blendFactor,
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
        showNotification('Processing failed. Please try again.', 'error');
    } finally {
        // Hide processing panel and re-enable controls
        processingPanel.style.display = 'none';
        processBtn.disabled = false;
        processNextBtn.disabled = false;
        resetMemoryBtn.disabled = false;
    }
}

function simulateMemoryUpdates(memorySize) {
    const slotsToUpdate = Math.min(32, memorySize);
    const updateCount = Math.floor(slotsToUpdate * 0.4); // Update ~40% of slots
    
    // Randomly activate some memory slots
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
}

function simulateProcessing(text, memorySize, memoryLayers, blendFactor, isNextSequence) {
    const wordCount = text.split(/\s+/).length;
    const baseParams = 110000000;
    
    // Calculate realistic metrics
    const memoryUsage = Math.min(95, 30 + (memorySize / 256 * 50) + (memoryLayers * 15) + (isNextSequence ? 10 : 0));
    const processingTime = Math.round(50 + (wordCount * 2) + (memorySize * 0.1) + (memoryLayers * 10));
    const paramCount = Math.round(baseParams + (memorySize * memoryLayers * 768 * 3));
    
    // Get sample-specific outputs if available
    let sampleType = appState.currentSample || 'single_sentence';
    if (!sampleOutputs[sampleType]) {
        sampleType = 'single_sentence';
    }
    
    const sampleData = sampleOutputs[sampleType];
    const contextSimilarity = isNextSequence ? 
        Math.min(0.95, (appState.sequencesProcessed * 0.15) + sampleData.context_similarity) : 
        sampleData.context_similarity;
    
    return {
        memoryUsage: memoryUsage.toFixed(1),
        processingTime: processingTime,
        paramCount: formatParamCount(paramCount),
        contextSimilarity: contextSimilarity.toFixed(2),
        originalOutput: sampleData.original,
        memoryEnhancedOutput: sampleData.memory_enhanced + (isNextSequence ? ' Enhanced by previous sequence memory.' : ''),
        attentionScores: sampleData.attention_scores,
        memorySlotsUsed: sampleData.memory_slots_used + (isNextSequence ? Math.floor(Math.random() * 10) : 0)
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

function exportResults() {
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
    
    const dataStr = JSON.stringify(results, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);
    
    const link = document.createElement('a');
    link.href = url;
    link.download = `memory-transformer-results-${Date.now()}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    
    URL.revokeObjectURL(url);
    showNotification('Results exported successfully!', 'success');
}

// Model Comparison
function initializeComparison() {
    // Chart will be initialized when tab is opened
}

function initializeChart() {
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

function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `status status--${type}`;
    notification.textContent = message;
    notification.style.position = 'fixed';
    notification.style.top = '20px';
    notification.style.right = '20px';
    notification.style.zIndex = '1000';
    notification.style.maxWidth = '300px';
    notification.style.animation = 'slideIn 0.3s ease';
    
    document.body.appendChild(notification);
    
    // Remove notification after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'fadeOut 0.3s ease forwards';
        setTimeout(() => {
            if (notification.parentNode) {
                document.body.removeChild(notification);
            }
        }, 300);
    }, 3000);
}

// Enhanced interactivity
document.addEventListener('DOMContentLoaded', function() {
    // Add hover effects to feature cards
    const featureCards = document.querySelectorAll('.feature-card');
    featureCards.forEach(card => {
        card.addEventListener('mouseenter', function() {
            this.style.transform = 'translateY(-4px) scale(1.02)';
        });
        
        card.addEventListener('mouseleave', function() {
            this.style.transform = 'translateY(0) scale(1)';
        });
    });
    
    // Add smooth scrolling for internal links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
    
    // Add keyboard navigation for tabs
    document.addEventListener('keydown', function(e) {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
            const activeTab = document.querySelector('.tab-btn.active');
            const allTabs = Array.from(document.querySelectorAll('.tab-btn'));
            const currentIndex = allTabs.indexOf(activeTab);
            
            let nextIndex;
            if (e.key === 'ArrowLeft') {
                nextIndex = currentIndex > 0 ? currentIndex - 1 : allTabs.length - 1;
            } else {
                nextIndex = currentIndex < allTabs.length - 1 ? currentIndex + 1 : 0;
            }
            
            const nextTab = allTabs[nextIndex];
            if (nextTab && document.activeElement === activeTab) {
                nextTab.click();
                nextTab.focus();
            }
        }
    });
    
    // Add progressive enhancement for range inputs
    const rangeInputs = document.querySelectorAll('input[type="range"]');
    rangeInputs.forEach(input => {
        const track = document.createElement('div');
        track.className = 'range-track';
        track.style.position = 'absolute';
        track.style.top = '50%';
        track.style.left = '0';
        track.style.right = '0';
        track.style.height = '6px';
        track.style.background = 'var(--color-primary)';
        track.style.borderRadius = 'var(--radius-full)';
        track.style.transform = 'translateY(-50%)';
        track.style.transformOrigin = 'left';
        track.style.pointerEvents = 'none';
        track.style.opacity = '0.3';
        
        input.parentElement.style.position = 'relative';
        input.parentElement.appendChild(track);
        
        function updateTrack() {
            const value = (input.value - input.min) / (input.max - input.min);
            track.style.transform = `translateY(-50%) scaleX(${value})`;
        }
        
        input.addEventListener('input', updateTrack);
        updateTrack();
    });
});

// Performance monitoring
let performanceMetrics = {
    tabSwitches: 0,
    demoRuns: 0,
    chartLoads: 0,
    sequencesProcessed: 0
};

// Track user interactions
function trackInteraction(action, details = {}) {
    performanceMetrics[action] = (performanceMetrics[action] || 0) + 1;
    
    if (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') {
        console.log(`Action: ${action}`, details, performanceMetrics);
    }
}

// Add CSS for notification animations
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes fadeOut {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
`;
document.head.appendChild(style);