/**
 * Canvas Kezelő Modul
 * Támogatja:
 * - Egér és érintőképernyős (Touch) rajzolást
 * - Ceruza és radír módot
 * - Állítható vonalvastagságot
 * - Visszavonási (Undo) előzményeket
 * - Automatikus eseménykiváltást (rajz befejezése után debounced felismerés)
 */

class DrawingCanvas {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');
        
        this.isDrawing = false;
        this.currentTool = 'pen'; // 'pen' vagy 'eraser'
        this.lineWidth = 14;
        this.history = [];
        this.maxHistory = 15;
        this.lastX = 0;
        this.lastY = 0;
        this.debounceTimer = null;

        this.initCanvas();
        this.bindEvents();
        this.saveState();
    }

    initCanvas() {
        // Fehér háttér inicializálása
        this.ctx.fillStyle = '#ffffff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
    }

    bindEvents() {
        // Egér események
        this.canvas.addEventListener('mousedown', (e) => this.startDrawing(e));
        this.canvas.addEventListener('mousemove', (e) => this.draw(e));
        window.addEventListener('mouseup', () => this.stopDrawing());

        // Érintőképernyős (Touch) események
        this.canvas.addEventListener('touchstart', (e) => {
            e.preventDefault();
            const touch = e.touches[0];
            this.startDrawing(touch);
        }, { passive: false });

        this.canvas.addEventListener('touchmove', (e) => {
            e.preventDefault();
            const touch = e.touches[0];
            this.draw(touch);
        }, { passive: false });

        window.addEventListener('touchend', () => this.stopDrawing());
    }

    getCoordinates(e) {
        const rect = this.canvas.getBoundingClientRect();
        const scaleX = this.canvas.width / rect.width;
        const scaleY = this.canvas.height / rect.height;
        return {
            x: (e.clientX - rect.left) * scaleX,
            y: (e.clientY - rect.top) * scaleY
        };
    }

    startDrawing(e) {
        this.isDrawing = true;
        const coords = this.getCoordinates(e);
        this.lastX = coords.x;
        this.lastY = coords.y;

        // Egyetlen pont rajzolása kattintásra is
        this.ctx.beginPath();
        this.ctx.arc(this.lastX, this.lastY, this.lineWidth / 2, 0, Math.PI * 2);
        this.ctx.fillStyle = (this.currentTool === 'eraser') ? '#ffffff' : '#000000';
        this.ctx.fill();

        if (this.debounceTimer) clearTimeout(this.debounceTimer);
    }

    draw(e) {
        if (!this.isDrawing) return;
        const coords = this.getCoordinates(e);

        this.ctx.beginPath();
        this.ctx.moveTo(this.lastX, this.lastY);
        this.ctx.lineTo(coords.x, coords.y);
        this.ctx.strokeStyle = (this.currentTool === 'eraser') ? '#ffffff' : '#000000';
        this.ctx.lineWidth = (this.currentTool === 'eraser') ? this.lineWidth * 2.5 : this.lineWidth;
        this.ctx.stroke();

        this.lastX = coords.x;
        this.lastY = coords.y;
    }

    stopDrawing() {
        if (!this.isDrawing) return;
        this.isDrawing = false;
        this.saveState();

        // Értesítés a rajz befejezéséről (élő felismeréshez)
        if (this.debounceTimer) clearTimeout(this.debounceTimer);
        this.debounceTimer = setTimeout(() => {
            const event = new CustomEvent('canvas:strokeFinished', {
                detail: { isEmpty: this.isEmpty() }
            });
            window.dispatchEvent(event);
        }, 450);
    }

    setTool(tool) {
        this.currentTool = tool;
    }

    setLineWidth(width) {
        this.lineWidth = parseInt(width, 10);
    }

    clear() {
        this.ctx.fillStyle = '#ffffff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        this.saveState();

        const event = new CustomEvent('canvas:cleared');
        window.dispatchEvent(event);
    }

    saveState() {
        if (this.history.length >= this.maxHistory) {
            this.history.shift();
        }
        this.history.push(this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height));
    }

    undo() {
        if (this.history.length > 1) {
            this.history.pop(); // Aktuális törlése
            const previousState = this.history[this.history.length - 1];
            this.ctx.putImageData(previousState, 0, 0);

            const event = new CustomEvent('canvas:strokeFinished', {
                detail: { isEmpty: this.isEmpty() }
            });
            window.dispatchEvent(event);
        }
    }

    isEmpty() {
        // Gyors ellenőrzés, hogy van-e rajz (fekete pixel a fehér alapon)
        const imgData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
        const data = imgData.data;
        for (let i = 0; i < data.length; i += 4) {
            // Ha nem fehér (R < 240)
            if (data[i] < 240) {
                return false;
            }
        }
        return true;
    }

    getImageDataURL() {
        return this.canvas.toDataURL('image/png');
    }

    drawPresetText(text) {
        this.clear();
        this.ctx.font = 'bold 54px Arial';
        this.ctx.fillStyle = '#000000';
        this.ctx.textAlign = 'center';
        this.ctx.textBaseline = 'middle';
        this.ctx.fillText(text, this.canvas.width / 2, this.canvas.height / 2);
        this.saveState();

        const event = new CustomEvent('canvas:strokeFinished', {
            detail: { isEmpty: false }
        });
        window.dispatchEvent(event);
    }
}
