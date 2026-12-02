/**
 * Fő Alkalmazás Kliens Logika (app.js)
 * Kezeli:
 * - API kommunikációt a FastAPI backenddel (/api/recognize, /api/metrics)
 * - KaTeX renderelést
 * - UI eseményeket, fülek váltását, modell összehasonlító kártyákat
 */

document.addEventListener('DOMContentLoaded', () => {
    // 1. Canvas példányosítása
    const canvas = new DrawingCanvas('paintCanvas');

    // DOM elemek
    const btnPen = document.getElementById('btnPen');
    const btnEraser = document.getElementById('btnEraser');
    const lineWidthInput = document.getElementById('lineWidth');
    const widthValueSpan = document.getElementById('widthValue');
    const btnUndo = document.getElementById('btnUndo');
    const btnClear = document.getElementById('btnClear');
    const btnRecognize = document.getElementById('btnRecognize');
    const realtimeToggle = document.getElementById('realtimeToggle');
    const activeModelSelect = document.getElementById('activeModel');

    // Kimeneti elemek
    const latexInputEl = document.getElementById('latexInput');
    const latexOutputEl = document.getElementById('latexOutput');
    const solutionStepsEl = document.getElementById('solutionSteps');
    const symbolBadgesEl = document.getElementById('symbolBadges');

    // Összehasonlító elemek
    const cnnPredEl = document.getElementById('cnnPred');
    const cnnConfEl = document.getElementById('cnnConf');
    const cnnLatencyEl = document.getElementById('cnnLatency');

    const sgdPredEl = document.getElementById('sgdPred');
    const sgdConfEl = document.getElementById('sgdConf');
    const sgdLatencyEl = document.getElementById('sgdLatency');

    const top3BarsEl = document.getElementById('top3Bars');

    // 2. Eszköztár eseménykezelők
    btnPen.addEventListener('click', () => {
        canvas.setTool('pen');
        btnPen.classList.add('active');
        btnEraser.classList.remove('active');
    });

    btnEraser.addEventListener('click', () => {
        canvas.setTool('eraser');
        btnEraser.classList.add('active');
        btnPen.classList.remove('active');
    });

    lineWidthInput.addEventListener('input', (e) => {
        const val = e.target.value;
        widthValueSpan.textContent = `${val}px`;
        canvas.setLineWidth(val);
    });

    btnUndo.addEventListener('click', () => canvas.undo());
    btnClear.addEventListener('click', () => {
        canvas.clear();
        resetOutputs();
    });

    btnRecognize.addEventListener('click', () => performRecognition());

    // 3. Fülek közötti váltás
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabPanes = document.querySelectorAll('.tab-pane');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');
            tabBtns.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            document.getElementById(targetTab).classList.add('active');

            // Ha az összehasonlító fülre váltunk, futtassunk egy összehasonlító felismerést
            if (targetTab === 'tab-comparison' && !canvas.isEmpty()) {
                performRecognition(true);
            }
        });
    });

    // 4. Gyors teszt sablonok gombjai
    document.querySelectorAll('.btn-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const text = chip.getAttribute('data-text');
            canvas.drawPresetText(text);
        });
    });

    // 5. Rajz befejezése esemény (élő felismeréshez)
    window.addEventListener('canvas:strokeFinished', (e) => {
        if (realtimeToggle.checked && !e.detail.isEmpty) {
            performRecognition();
        }
    });

    window.addEventListener('canvas:cleared', () => {
        resetOutputs();
    });

    activeModelSelect.addEventListener('change', () => {
        if (!canvas.isEmpty()) {
            performRecognition();
        }
    });

    // 6. Felismerési kérés a backend felé
    async function performRecognition(forceCompare = false) {
        if (canvas.isEmpty()) {
            resetOutputs();
            return;
        }

        const isCompareTab = document.getElementById('tab-comparison').classList.contains('active');
        const compareAll = forceCompare || isCompareTab;
        const selectedModel = activeModelSelect.value;
        const imgData = canvas.getImageDataURL();

        try {
            const response = await fetch('/api/recognize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image: imgData,
                    model: selectedModel,
                    compare_all: compareAll
                })
            });

            if (!response.ok) {
                console.error("API hiba:", response.statusText);
                return;
            }

            const data = await response.json();
            renderResults(data, compareAll);

        } catch (err) {
            console.error("Hálózati hiba a felismerés során:", err);
        }
    }

    // 7. Eredmények megjelenítése
    function renderResults(data, compareAll) {
        if (data.status !== 'success' || !data.symbols || data.symbols.length === 0) {
            resetOutputs();
            return;
        }

        // A) KaTeX képlet és szimbólumok
        const rawExpr = data.raw_expression || '';
        renderLatex(latexInputEl, rawExpr || '\\text{Nem sikerült beolvasni}');

        // B) PhotoMath megoldás
        if (data.math_result && data.math_result.status === 'success') {
            const resLatex = data.math_result.result_latex || data.math_result.result_text;
            renderLatex(latexOutputEl, resLatex);

            // Levezetési lépések
            solutionStepsEl.innerHTML = '';
            if (data.math_result.steps && data.math_result.steps.length > 0) {
                data.math_result.steps.forEach(step => {
                    const li = document.createElement('li');
                    renderLatex(li, step);
                    solutionStepsEl.appendChild(li);
                });
            } else {
                solutionStepsEl.innerHTML = '<li>Kész kifejezés kiértékelve.</li>';
            }
        } else {
            latexOutputEl.innerHTML = '<span class="placeholder-text">Kifejezés nem megoldható</span>';
            solutionStepsEl.innerHTML = `<li style="color: #f87171;">${data.math_result ? data.math_result.message : 'Érvénytelen szintaxis'}</li>`;
        }

        // C) Szimbólum jelvények (Badges)
        symbolBadgesEl.innerHTML = '';
        data.symbols.forEach((sym, idx) => {
            const badge = document.createElement('div');
            badge.className = 'symbol-badge';
            const confPercent = Math.round((sym.confidence || 0) * 100);
            badge.innerHTML = `
                <span class="symbol-char">${sym.prediction}</span>
                <span class="symbol-conf">${confPercent}%</span>
            `;
            symbolBadgesEl.appendChild(badge);
        });

        // D) Modellek összehasonlítása (ha aktív)
        if (compareAll && data.symbols.length > 0) {
            updateComparisonTab(data.symbols);
        }
    }

    function updateComparisonTab(symbols) {
        // Ha van szimbólum összehasonlítás, jelenítsük meg a kártyákon
        // Vegyük az első vagy legfontosabb szimbólum adatait mintaként
        const firstSym = symbols[0];
        if (firstSym && firstSym.comparison) {
            const cnn = firstSym.comparison.cnn;
            const sgd = firstSym.comparison.sgd;

            if (cnn) {
                cnnPredEl.textContent = symbols.map(s => s.comparison.cnn.prediction).join('');
                cnnConfEl.textContent = `${Math.round(cnn.confidence * 100)}%`;
                cnnLatencyEl.textContent = `${cnn.inference_time_ms} ms`;
            }
            if (sgd) {
                sgdPredEl.textContent = symbols.map(s => s.comparison.sgd.prediction).join('');
                sgdConfEl.textContent = `${Math.round(sgd.confidence * 100)}%`;
                sgdLatencyEl.textContent = `${sgd.inference_time_ms} ms`;
            }

            // Top 3 barchart az első szimbólumra
            if (cnn && cnn.top3) {
                top3BarsEl.innerHTML = '';
                cnn.top3.forEach(item => {
                    const row = document.createElement('div');
                    row.className = 'top3-row';
                    row.innerHTML = `
                        <span class="top3-label">${item.class}</span>
                        <div class="top3-bar-wrap">
                            <div class="top3-bar-fill" style="width: ${item.probability}%;"></div>
                        </div>
                        <span class="top3-percent">${item.probability}%</span>
                    `;
                    top3BarsEl.appendChild(row);
                });
            }
        }
    }

    function renderLatex(container, latexStr) {
        if (window.katex) {
            try {
                window.katex.render(latexStr, container, {
                    throwOnError: false,
                    displayMode: false
                });
                return;
            } catch (e) {
                console.warn("KaTeX hiba:", e);
            }
        }
        container.textContent = latexStr;
    }

    function resetOutputs() {
        latexInputEl.innerHTML = '<span class="placeholder-text">Rajzolj valamit a bal oldali táblára...</span>';
        latexOutputEl.innerHTML = '<span class="placeholder-text">-</span>';
        solutionStepsEl.innerHTML = '<li class="placeholder-step">A levezetési lépések itt jelennek meg.</li>';
        symbolBadgesEl.innerHTML = '<span class="placeholder-text">Nincs detektált szimbólum</span>';
        top3BarsEl.innerHTML = '<span class="placeholder-text">Rajzolj egy szimbólumot a vizsgálathoz.</span>';

        cnnPredEl.textContent = '-';
        cnnConfEl.textContent = '-';
        cnnLatencyEl.textContent = '-';

        sgdPredEl.textContent = '-';
        sgdConfEl.textContent = '-';
        sgdLatencyEl.textContent = '-';
    }

    // Metrikák betöltése inicializáláskor
    async function loadMetrics() {
        try {
            const res = await fetch('/api/metrics');
            if (res.ok) {
                const data = await res.json();
                if (data.metrics && Object.keys(data.metrics).length > 0) {
                    const tbody = document.getElementById('metricsTableBody');
                    tbody.innerHTML = '';
                    for (const [modelName, m] of Object.entries(data.metrics)) {
                        const tr = document.createElement('tr');
                        const badgeClass = m.accuracy >= 95 ? 'badge-success' : 'badge-warning';
                        tr.innerHTML = `
                            <td><strong>${modelName}</strong></td>
                            <td><span class="${badgeClass}">${m.accuracy}%</span></td>
                            <td>${m.precision ?? '-'}%</td>
                            <td>${m.recall ?? '-'}%</td>
                            <td>${m.f1_score ?? '-'}%</td>
                            <td>${m.size_kb} KB</td>
                        `;
                        tbody.appendChild(tr);
                    }
                }
            }
        } catch (e) {
            console.log("Metrikák még nem elérhetőek:", e);
        }
    }

    loadMetrics();
});
