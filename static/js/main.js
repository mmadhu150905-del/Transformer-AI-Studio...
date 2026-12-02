/**
 * TransformerStudio AI - Interactive Frontend Controller
 * Module 10: Transformers - Architecture Deep Dive & Model Families
 */

let currentTraceData = null;
let currentHeadIndex = 0;
let currentMask = 'bidirectional';
let activeStepIndex = 0;

// Initialize on DOM Ready
document.addEventListener('DOMContentLoaded', () => {
    executeBlockTrace();
    loadModelFamilies();
    loadDecisionPresets();
    updateScalingStats();
});

// =========================================================================
// TAB SWITCHING
// =========================================================================
function switchTab(tabKey) {
    const tabs = ['tracer', 'attention', 'families', 'decision', 'scaling'];
    tabs.forEach(t => {
        const btn = document.getElementById(`tab-btn-${t}`);
        const content = document.getElementById(`tab-${t}`);
        if (btn) {
            if (t === tabKey) {
                btn.className = 'tab-btn active px-4 py-2 rounded-xl text-xs sm:text-sm font-bold bg-purple-600 text-white transition flex items-center space-x-2';
            } else {
                btn.className = 'tab-btn px-4 py-2 rounded-xl text-xs sm:text-sm font-medium bg-slate-900 text-slate-400 hover:text-slate-200 border border-slate-800 transition flex items-center space-x-2';
            }
        }
        if (content) {
            if (t === tabKey) {
                content.classList.remove('hidden');
            } else {
                content.classList.add('hidden');
            }
        }
    });

    if (tabKey === 'attention' && currentTraceData) {
        renderAttentionHeatmap(currentHeadIndex);
    }
}

// =========================================================================
// 1. TRANSFORMER BLOCK TRACER MODULE
// =========================================================================
function setTraceMask(mask) {
    currentMask = mask;
    const bidiBtn = document.getElementById('mask-bidi-btn');
    const causalBtn = document.getElementById('mask-causal-btn');

    if (mask === 'bidirectional') {
        bidiBtn.className = 'mask-btn px-3 py-1 rounded-lg font-bold bg-purple-600 text-white text-xs transition';
        causalBtn.className = 'mask-btn px-3 py-1 rounded-lg font-medium text-slate-400 hover:text-slate-200 text-xs transition';
    } else {
        bidiBtn.className = 'mask-btn px-3 py-1 rounded-lg font-medium text-slate-400 hover:text-slate-200 text-xs transition';
        causalBtn.className = 'mask-btn px-3 py-1 rounded-lg font-bold bg-purple-600 text-white text-xs transition';
    }
    executeBlockTrace();
}

function setTraceText(text) {
    const input = document.getElementById('trace-input-text');
    if (input) {
        input.value = text;
        executeBlockTrace();
    }
}

async function executeBlockTrace() {
    const input = document.getElementById('trace-input-text');
    const text = input ? input.value.trim() : 'Transformers power modern LLMs';
    if (!text) {
        showToast('Please enter an input sentence.', 'warning');
        return;
    }

    try {
        const res = await fetch('/api/trace-block', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, mask_type: currentMask })
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Failed to trace Transformer block');
        }

        currentTraceData = await res.json();

        // Update token badge
        const badge = document.getElementById('trace-tokens-badge');
        if (badge) {
            badge.innerText = `${currentTraceData.seq_len} Tokens: [${currentTraceData.tokens.join(', ')}]`;
        }

        // Render steps list
        renderStepsList(currentTraceData.steps);

        // Inspect first step or keep active
        const stepToInspect = (activeStepIndex < currentTraceData.steps.length) ? activeStepIndex : 0;
        inspectStep(stepToInspect);

        // Render attention heatmap
        renderAttentionHeatmap(currentHeadIndex);

    } catch (e) {
        console.error(e);
        showToast(`Tracer error: ${e.message}`, 'error');
    }
}

function renderStepsList(steps) {
    const container = document.getElementById('trace-steps-container');
    if (!container) return;

    let html = '';
    steps.forEach((s, idx) => {
        const isActive = (idx === activeStepIndex);
        const activeClass = isActive ? 'active' : '';
        html += `
            <div 
                id="step-item-${idx}" 
                onclick="inspectStep(${idx})"
                class="step-item ${activeClass} p-3 rounded-xl cursor-pointer flex items-center justify-between gap-3 bg-slate-900/60"
            >
                <div class="flex items-center space-x-3 min-w-0">
                    <span class="w-6 h-6 rounded-lg bg-slate-800 border border-slate-700 flex items-center justify-center text-xs font-mono font-bold text-purple-400 flex-shrink-0">
                        ${s.step}
                    </span>
                    <div class="min-w-0">
                        <div class="text-xs font-bold text-slate-100 truncate">${s.name}</div>
                        <div class="text-[11px] font-mono text-purple-400/90 truncate">${s.equation}</div>
                    </div>
                </div>
                <div class="flex items-center space-x-2 flex-shrink-0">
                    <span class="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-950 text-slate-400 border border-slate-800">
                        ${JSON.stringify(s.shape)}
                    </span>
                    <i class="fa-solid fa-chevron-right text-slate-600 text-xs"></i>
                </div>
            </div>
        `;
    });

    container.innerHTML = html;
}

function inspectStep(idx) {
    if (!currentTraceData || !currentTraceData.steps[idx]) return;
    activeStepIndex = idx;
    const step = currentTraceData.steps[idx];

    // Update active highlight on left list
    document.querySelectorAll('.step-item').forEach((el, i) => {
        if (i === idx) {
            el.classList.add('active');
        } else {
            el.classList.remove('active');
        }
    });

    // Update Step Badge
    const badge = document.getElementById('active-step-badge');
    if (badge) {
        badge.innerText = `Step ${step.step} of 11`;
    }

    // Update Right Inspector Card
    const inspector = document.getElementById('step-detail-card');
    if (!inspector) return;

    let statsHtml = '';
    if (step.stats) {
        statsHtml = `
            <div class="grid grid-cols-4 gap-2 pt-2 border-t border-slate-800 text-[11px] font-mono">
                <div class="p-2 rounded bg-slate-950/80 border border-slate-800/80 text-center">
                    <span class="text-slate-500 block text-[9px] uppercase">Mean</span>
                    <span class="text-purple-300 font-bold">${step.stats.mean !== undefined ? step.stats.mean : (step.stats.Q_mean || 0).toFixed(3)}</span>
                </div>
                <div class="p-2 rounded bg-slate-950/80 border border-slate-800/80 text-center">
                    <span class="text-slate-500 block text-[9px] uppercase">Std Dev</span>
                    <span class="text-cyan-300 font-bold">${step.stats.std !== undefined ? step.stats.std : (step.stats.K_mean || 0).toFixed(3)}</span>
                </div>
                <div class="p-2 rounded bg-slate-950/80 border border-slate-800/80 text-center">
                    <span class="text-slate-500 block text-[9px] uppercase">Min</span>
                    <span class="text-amber-300 font-bold">${step.stats.min !== undefined ? step.stats.min : (step.stats.V_mean || 0).toFixed(3)}</span>
                </div>
                <div class="p-2 rounded bg-slate-950/80 border border-slate-800/80 text-center">
                    <span class="text-slate-500 block text-[9px] uppercase">Max</span>
                    <span class="text-emerald-300 font-bold">${step.stats.max !== undefined ? step.stats.max : '-'}</span>
                </div>
            </div>
        `;
    }

    // Format Preview Data
    let previewContent = '';
    if (Array.isArray(step.preview)) {
        if (Array.isArray(step.preview[0])) {
            // 2D Matrix preview
            previewContent = step.preview.map(row => 
                `[ ${row.map(v => typeof v === 'number' ? v.toFixed(3) : v).join(', ')} ]`
            ).join('\n');
        } else {
            // 1D vector preview
            previewContent = `[ ${step.preview.map(v => typeof v === 'number' ? v.toFixed(4) : v).join(', ')} ]`;
        }
    } else if (step.top_token_id !== undefined) {
        previewContent = `Top Predicted Token ID: ${step.top_token_id} (Vocabulary size: 1000)`;
    } else {
        previewContent = JSON.stringify(step.preview, null, 2);
    }

    inspector.innerHTML = `
        <div class="space-y-4">
            <div>
                <div class="flex items-center justify-between">
                    <span class="text-[11px] font-bold text-purple-400 uppercase tracking-wider">Step ${step.step} Tensor Operation</span>
                    <span class="px-2 py-0.5 rounded text-[10px] font-mono bg-purple-950 text-purple-300 border border-purple-800">
                        ${step.shape_label || JSON.stringify(step.shape)}
                    </span>
                </div>
                <h4 class="text-base font-bold text-white mt-1">${step.name}</h4>
            </div>

            <!-- Mathematical Equation -->
            <div class="p-3 bg-slate-950 rounded-xl border border-purple-900/60 font-mono text-xs text-purple-200 shadow-inner flex items-center justify-between">
                <div>
                    <span class="text-slate-500 mr-2 text-[10px]">EQUATION:</span>
                    <span class="font-bold text-purple-300">${escapeHtml(step.equation)}</span>
                </div>
                <i class="fa-solid fa-square-root-variable text-purple-500/70"></i>
            </div>

            <!-- Summary / Concept -->
            <div class="text-xs text-slate-300 leading-relaxed bg-slate-900/60 p-3 rounded-xl border border-slate-800">
                ${step.summary}
            </div>

            <!-- Tensor Stats -->
            ${statsHtml}

            <!-- Tensor Numerical Preview -->
            <div class="space-y-1.5 pt-1">
                <div class="flex items-center justify-between text-[11px] font-mono text-slate-400">
                    <span class="flex items-center"><i class="fa-solid fa-microchip text-slate-500 mr-1.5"></i> Tensor Values Sample:</span>
                    <span class="text-[10px] text-slate-500">Shape: ${JSON.stringify(step.shape)}</span>
                </div>
                <pre class="p-3 rounded-xl bg-slate-950 border border-slate-800 font-mono text-[11px] text-cyan-300 overflow-x-auto max-h-40 leading-tight"><code>${previewContent}</code></pre>
            </div>
        </div>
    `;
}

// =========================================================================
// 2. MULTI-HEAD ATTENTION HEATMAP
// =========================================================================
function selectAttentionHead(headIdx) {
    currentHeadIndex = headIdx;
    for (let i = 0; i < 4; i++) {
        const btn = document.getElementById(`head-btn-${i}`);
        if (btn) {
            if (i === headIdx) {
                btn.className = 'head-btn px-2.5 py-1 rounded-lg font-bold bg-purple-600 text-white text-xs transition';
            } else {
                btn.className = 'head-btn px-2.5 py-1 rounded-lg font-medium text-slate-400 hover:text-slate-200 text-xs transition';
            }
        }
    }
    renderAttentionHeatmap(headIdx);
}

function renderAttentionHeatmap(headIdx) {
    const container = document.getElementById('attention-heatmap-container');
    if (!container) return;

    if (!currentTraceData || !currentTraceData.attention_maps) {
        container.innerHTML = `<div class="p-8 text-center text-slate-500 text-xs">Run a block trace first to generate attention matrices.</div>`;
        return;
    }

    const tokens = currentTraceData.tokens;
    const matrix = currentTraceData.attention_maps[headIdx];
    if (!matrix) return;

    let html = `
        <div class="flex flex-col items-center">
            <div class="text-[11px] text-purple-400 font-mono mb-2">
                Attention Matrix · Head ${headIdx + 1} of 4 (${currentMask.toUpperCase()} Mask)
            </div>
            <table class="heatmap-table">
                <thead>
                    <tr>
                        <th class="p-1 text-[11px] font-mono text-slate-500 text-right pr-2">Q \\ K</th>
    `;

    tokens.forEach(tok => {
        html += `<th class="p-1 text-[11px] font-mono text-purple-300 text-center font-bold max-w-[60px] truncate" title="${tok}">${escapeHtml(tok)}</th>`;
    });

    html += `</tr></thead><tbody>`;

    tokens.forEach((qTok, rIdx) => {
        html += `
            <tr>
                <td class="p-1 text-[11px] font-mono text-purple-300 text-right pr-2 font-bold max-w-[60px] truncate" title="${qTok}">${escapeHtml(qTok)}</td>
        `;

        tokens.forEach((kTok, cIdx) => {
            const weight = matrix[rIdx][cIdx];
            const pct = (weight * 100).toFixed(1);
            // Dynamic purple alpha
            const bgAlpha = Math.max(0.08, weight * 0.95);
            const textColor = weight > 0.4 ? '#ffffff' : '#94a3b8';
            const borderStyle = weight > 0.5 ? 'border: 1px solid rgba(192, 132, 252, 0.6);' : 'border: 1px solid rgba(51, 65, 85, 0.4);';

            html += `
                <td>
                    <div 
                        class="heatmap-cell flex flex-col items-center justify-center text-[10px] font-mono"
                        style="background-color: rgba(168, 85, 247, ${bgAlpha}); color: ${textColor}; ${borderStyle}"
                        title="Query: '${qTok}' -> Key: '${kTok}' | Attention: ${(weight).toFixed(4)} (${pct}%)"
                    >
                        <span class="font-bold">${weight.toFixed(2)}</span>
                    </div>
                </td>
            `;
        });

        html += `</tr>`;
    });

    html += `</tbody></table></div>`;
    container.innerHTML = html;
}

// =========================================================================
// 3. THE THREE MODEL FAMILIES ARENA
// =========================================================================
async function loadModelFamilies() {
    const container = document.getElementById('model-families-cards');
    if (!container) return;

    try {
        const res = await fetch('/api/model-families');
        if (!res.ok) throw new Error('Failed to load model families');
        const familyCatalog = await res.json();
        const families = Array.isArray(familyCatalog)
            ? familyCatalog
            : Object.values(familyCatalog);

        let html = '';
        families.forEach(fam => {
            const isEncoder = fam.id === 'encoder_only';
            const isDecoder = fam.id === 'decoder_only';
            const accentColor = isEncoder ? 'cyan' : (isDecoder ? 'purple' : 'emerald');
            const icon = isEncoder ? 'fa-magnifying-glass' : (isDecoder ? 'fa-bolt' : 'fa-shuffle');

            html += `
                <div class="glass-card rounded-2xl p-5 border border-slate-800 flex flex-col justify-between space-y-4 hover:border-${accentColor}-500/50 transition shadow-xl">
                    <div class="space-y-3">
                        <!-- Header -->
                        <div class="flex items-center justify-between pb-2 border-b border-slate-800">
                            <div>
                                <span class="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-${accentColor}-950 text-${accentColor}-400 border border-${accentColor}-800">
                                    ${fam.attention_type}
                                </span>
                                <h4 class="text-base font-bold text-white mt-1.5 flex items-center">
                                    <i class="fa-solid ${icon} text-${accentColor}-400 mr-2"></i> ${fam.name}
                                </h4>
                            </div>
                        </div>

                        <!-- Tagline & Archetype -->
                        <p class="text-xs text-slate-300 font-medium">${fam.tagline}</p>
                        <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 text-[11px] font-mono text-purple-300">
                            <span class="text-slate-500 block text-[9px] uppercase">Archetype Models:</span>
                            ${fam.archetype}
                        </div>

                        <!-- Objective & Mask -->
                        <div class="space-y-1.5 text-xs text-slate-300">
                            <div>
                                <span class="font-bold text-slate-400 block text-[10px] uppercase">Pretraining Objective:</span>
                                <p class="text-slate-300 leading-snug">${fam.training_objective}</p>
                            </div>
                            <div class="pt-1">
                                <span class="font-bold text-slate-400 block text-[10px] uppercase">Attention Mask:</span>
                                <p class="text-slate-400 font-mono text-[11px]">${fam.mask_pattern}</p>
                            </div>
                        </div>

                        <!-- Canonical Models -->
                        <div class="pt-2 border-t border-slate-800 space-y-1.5">
                            <span class="text-[10px] font-bold text-slate-400 uppercase block">Canonical Open Implementations:</span>
                            <div class="space-y-1">
                                ${fam.canonical_models.map(m => `
                                    <div class="p-1.5 rounded bg-slate-950/60 border border-slate-800/80 flex items-center justify-between text-[11px]">
                                        <span class="text-slate-200 font-semibold">${m.name}</span>
                                        <span class="text-[10px] font-mono text-purple-400">${m.params}</span>
                                    </div>
                                `).join('')}
                            </div>
                        </div>

                        <!-- Best For Tasks -->
                        <div class="pt-2 border-t border-slate-800">
                            <span class="text-[10px] font-bold text-slate-400 uppercase block mb-1">Optimal Enterprise Workloads:</span>
                            <ul class="text-[11px] text-slate-400 space-y-1">
                                ${fam.best_for_tasks.map(t => `<li class="flex items-center"><i class="fa-solid fa-check text-${accentColor}-400 mr-1.5 text-[9px]"></i> ${t}</li>`).join('')}
                            </ul>
                        </div>
                    </div>
                </div>
            `;
        });

        container.innerHTML = html;
    } catch (e) {
        console.error(e);
        container.innerHTML = `<div class="col-span-3 p-6 text-center text-rose-400 text-xs">Failed to load model families catalog.</div>`;
    }
}

// =========================================================================
// 4. TASK-TO-ARCHITECTURE DECISION ENGINE
// =========================================================================
async function loadDecisionPresets() {
    const container = document.getElementById('decision-presets-container');
    if (!container) return;

    try {
        const res = await fetch('/api/preset-tasks');
        if (!res.ok) throw new Error('Failed to load presets');
        const presets = await res.json();

        let html = '';
        presets.forEach(p => {
            html += `
                <button 
                    onclick="selectPresetTask('${p.description.replace(/'/g, "\\'")}')" 
                    class="chip px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white border border-slate-800 text-xs flex items-center space-x-1.5"
                >
                    <span class="w-2 h-2 rounded-full bg-purple-500"></span>
                    <span>${p.name}</span>
                </button>
            `;
        });

        container.innerHTML = html;
    } catch (e) {
        console.error(e);
    }
}

function selectPresetTask(desc) {
    const input = document.getElementById('custom-task-input');
    if (input) {
        input.value = desc;
        evaluateTask();
    }
}

async function evaluateTask() {
    const input = document.getElementById('custom-task-input');
    const task = input ? input.value.trim() : '';
    if (!task) {
        showToast('Please type a task description or select a preset.', 'warning');
        return;
    }

    try {
        const res = await fetch('/api/recommend-architecture', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ task })
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Evaluation failed');
        }

        const data = await res.json();
        renderDecisionResult(data);
    } catch (e) {
        console.error(e);
        showToast(`Evaluation error: ${e.message}`, 'error');
    }
}

function renderDecisionResult(data) {
    const container = document.getElementById('decision-result-container');
    if (!container) return;

    const isEnc = data.recommended_family.includes('Encoder-Only');
    const isDec = data.recommended_family.includes('Decoder-Only');
    const accent = isEnc ? 'cyan' : (isDec ? 'purple' : 'emerald');

    container.className = 'glass-card rounded-2xl p-6 border border-purple-500/40 space-y-5 shadow-2xl animate-fade-in';
    container.innerHTML = `
        <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div>
                <span class="text-xs font-mono font-bold text-slate-500 uppercase">Architecture Evaluation Complete</span>
                <h4 class="text-xl font-bold text-white flex items-center mt-1">
                    <i class="fa-solid fa-trophy text-amber-400 mr-2.5"></i>
                    ${data.recommended_family}
                </h4>
            </div>
            <div class="flex items-center space-x-2">
                <span class="px-3 py-1 rounded-xl text-xs font-mono font-bold bg-${accent}-950 text-${accent}-300 border border-${accent}-800">
                    Confidence: ${data.confidence_score}%
                </span>
                <span class="px-3 py-1 rounded-xl text-xs font-mono bg-slate-900 text-slate-300 border border-slate-800">
                    ${data.archetype}
                </span>
            </div>
        </div>

        <!-- Rationale -->
        <div class="space-y-1.5">
            <span class="text-xs font-bold text-slate-400 uppercase tracking-wider">System Rationale</span>
            <p class="text-sm text-slate-200 leading-relaxed bg-slate-900/60 p-4 rounded-xl border border-slate-800">
                ${data.rationale}
            </p>
        </div>

        <!-- Inference Specs & Recommended Models Grid -->
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <!-- Models List -->
            <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
                <span class="text-xs font-bold text-purple-400 uppercase tracking-wider block">Recommended Production Models</span>
                <div class="space-y-1.5">
                    ${data.recommended_open_models.map(m => `
                        <div class="p-2.5 rounded-lg bg-slate-950 border border-slate-800/80 flex items-center justify-between text-xs">
                            <div>
                                <span class="font-bold text-white block">${m.name}</span>
                                <span class="text-[11px] text-slate-400">${m.pros}</span>
                            </div>
                            <span class="font-mono text-purple-400 font-bold ml-2">${m.params}</span>
                        </div>
                    `).join('')}
                </div>
            </div>

            <!-- Inference Profile -->
            <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3 flex flex-col justify-between">
                <div>
                    <span class="text-xs font-bold text-purple-400 uppercase tracking-wider block mb-2">Production Runtime Profile</span>
                    <div class="space-y-2 text-xs">
                        <div class="flex justify-between p-2 rounded bg-slate-950 border border-slate-800">
                            <span class="text-slate-400">Throughput Target:</span>
                            <span class="font-mono font-bold text-slate-200">${data.inference_profile.throughput}</span>
                        </div>
                        <div class="flex justify-between p-2 rounded bg-slate-950 border border-slate-800">
                            <span class="text-slate-400">Target Latency:</span>
                            <span class="font-mono font-bold text-emerald-400">${data.inference_profile.latency}</span>
                        </div>
                        <div class="flex justify-between p-2 rounded bg-slate-950 border border-slate-800">
                            <span class="text-slate-400">Hardware VRAM Footprint:</span>
                            <span class="font-mono font-bold text-cyan-400">${data.inference_profile.memory_footprint}</span>
                        </div>
                    </div>
                </div>

                <div class="pt-2 text-[11px] text-slate-500 font-mono">
                    Attention Mask: <strong>${data.mask_type}</strong>
                </div>
            </div>
        </div>
    `;
    container.classList.remove('hidden');
    container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// =========================================================================
// 5. PARAMETRIC & KV-CACHE SCALING LAWS CALCULATOR
// =========================================================================
const PRESET_VALUES = {
    bert_base: { d_model: 768, n_heads: 12, n_layers: 12, d_ff: 3072, vocab_size: 30522, context_len: 512 },
    gpt2_small: { d_model: 768, n_heads: 12, n_layers: 12, d_ff: 3072, vocab_size: 50257, context_len: 1024 },
    t5_base: { d_model: 768, n_heads: 12, n_layers: 12, d_ff: 3072, vocab_size: 32128, context_len: 512 },
    llama3_8b: { d_model: 4096, n_heads: 32, n_layers: 32, d_ff: 14336, vocab_size: 128256, context_len: 8192 }
};

function loadScalingPreset(presetKey) {
    const cfg = PRESET_VALUES[presetKey];
    if (!cfg) return;

    document.getElementById('input-d-model').value = cfg.d_model;
    document.getElementById('input-n-heads').value = cfg.n_heads;
    document.getElementById('input-n-layers').value = cfg.n_layers;
    document.getElementById('input-d-ff').value = cfg.d_ff;
    document.getElementById('input-vocab-size').value = cfg.vocab_size;
    document.getElementById('input-context-len').value = cfg.context_len;

    updateScalingStats();
}

async function updateScalingStats() {
    const d_model = parseInt(document.getElementById('input-d-model').value);
    const n_heads = parseInt(document.getElementById('input-n-heads').value);
    const n_layers = parseInt(document.getElementById('input-n-layers').value);
    const d_ff = parseInt(document.getElementById('input-d-ff').value);
    const vocab_size = parseInt(document.getElementById('input-vocab-size').value);
    const context_len = parseInt(document.getElementById('input-context-len').value);

    // Update labels
    document.getElementById('label-d-model').innerText = d_model.toLocaleString();
    document.getElementById('label-n-heads').innerText = n_heads.toString();
    document.getElementById('label-n-layers').innerText = n_layers.toString();
    document.getElementById('label-d-ff').innerText = d_ff.toLocaleString();
    document.getElementById('label-vocab-size').innerText = vocab_size.toLocaleString();
    document.getElementById('label-context-len').innerText = context_len.toLocaleString();

    try {
        const res = await fetch('/api/calculate-scaling', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                d_model, n_heads, n_layers, d_ff, vocab_size, context_len
            })
        });

        if (!res.ok) throw new Error('Calculation failed');
        const stats = await res.json();
        renderScalingCards(stats);
    } catch (e) {
        console.error(e);
    }
}

function renderScalingCards(stats) {
    const grid = document.getElementById('scaling-metrics-grid');
    if (!grid) return;

    const b = stats.breakdown;
    const r = stats.runtime_memory;

    let paramDisplay = '';
    if (b.total_parameters_billion >= 1) {
        paramDisplay = `${b.total_parameters_billion} B`;
    } else {
        paramDisplay = `${b.total_parameters_million} M`;
    }

    grid.innerHTML = `
        <!-- Card 1: Total Parameters -->
        <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
            <span class="text-[10px] font-mono uppercase text-slate-400 block">Total Parameters</span>
            <div class="text-xl font-bold font-mono text-purple-400">${paramDisplay}</div>
            <div class="text-[11px] text-slate-500 font-mono">
                ${b.total_parameters.toLocaleString()} weights
            </div>
        </div>

        <!-- Card 2: Weights VRAM (FP16) -->
        <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
            <span class="text-[10px] font-mono uppercase text-slate-400 block">Model Weights RAM</span>
            <div class="text-xl font-bold font-mono text-cyan-400">${r.weights_ram_gb} GB</div>
            <div class="text-[11px] text-slate-500 font-mono">
                At 16-bit FP16 precision
            </div>
        </div>

        <!-- Card 3: KV-Cache Footprint -->
        <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
            <span class="text-[10px] font-mono uppercase text-slate-400 block">KV-Cache per Request</span>
            <div class="text-xl font-bold font-mono text-emerald-400">${r.kv_cache_mb_full_context} MB</div>
            <div class="text-[11px] text-slate-500 font-mono">
                At full ${stats.context_len.toLocaleString()} context
            </div>
        </div>

        <!-- Card 4: FLOPs per Token -->
        <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
            <span class="text-[10px] font-mono uppercase text-slate-400 block">Compute FLOPs/Token</span>
            <div class="text-xl font-bold font-mono text-amber-400">${r.flops_per_token_giga} GFLOPs</div>
            <div class="text-[11px] text-slate-500 font-mono">
                Forward pass complexity
            </div>
        </div>
    `;
}

// =========================================================================
// TOAST NOTIFICATIONS & HELPERS
// =========================================================================
function showToast(msg, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const toast = document.createElement('div');
    const color = type === 'error' ? 'bg-rose-950 border-rose-800 text-rose-200' :
                  type === 'warning' ? 'bg-amber-950 border-amber-800 text-amber-200' :
                  'bg-slate-900 border-purple-800 text-purple-200';

    toast.className = `p-3 rounded-xl border text-xs shadow-xl pointer-events-auto transition-all transform duration-300 opacity-0 translate-y-2 ${color}`;
    toast.innerHTML = `<i class="fa-solid fa-circle-info mr-2"></i> ${escapeHtml(msg)}`;

    container.appendChild(toast);
    setTimeout(() => {
        toast.classList.remove('opacity-0', 'translate-y-2');
    }, 10);

    setTimeout(() => {
        toast.classList.add('opacity-0', 'translate-y-2');
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}

function escapeHtml(str) {
    if (!str) return '';
    return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}
