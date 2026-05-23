/* ── Overview Page Logic ──────────────────────────── */

(function () {
    let resonanceChart = null;
    let fftChart = null;
    const sessionStart = Date.now();
    const resonanceData = [];
    const MAX_POINTS = 120;

    // ── Source Toggle (Overview page) ─────────────────
    document.querySelectorAll('#page-overview .source-toggle .seg-btn').forEach(btn => {
        btn.addEventListener('click', function () {
            this.parentElement.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
            this.classList.add('active');

            const source = this.dataset.source;
            const videoBar = document.getElementById('video-input-bar');
            const ipCamBar = document.getElementById('ip-cam-input-bar');

            if (source === 'video') {
                if (videoBar) videoBar.style.display = 'flex';
                if (ipCamBar) ipCamBar.style.display = 'none';
            } else if (source === 'ipcam') {
                if (videoBar) videoBar.style.display = 'none';
                if (ipCamBar) ipCamBar.style.display = 'flex';
                // Stop the webcam immediately so laptop camera stops
                fetch('/api/source', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ type: 'ipcam', url: '' })
                }).catch(() => { });
            } else {
                if (videoBar) videoBar.style.display = 'none';
                if (ipCamBar) ipCamBar.style.display = 'none';
                fetch('/api/source', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ type: 'webcam' })
                });
            }
        });
    });

    // ── IP Camera Connect Handler ─────────────────────
    const ipcamConnectBtn = document.getElementById('ipcam-connect-btn');
    if (ipcamConnectBtn) {
        ipcamConnectBtn.addEventListener('click', async () => {
            const urlInput = document.getElementById('ipcam-url-input');
            const statusEl = document.getElementById('ipcam-status');
            const url = urlInput?.value?.trim();

            if (!url) {
                if (statusEl) statusEl.textContent = '⚠ ENTER A VALID URL';
                return;
            }

            if (statusEl) statusEl.textContent = 'CONNECTING...';

            try {
                const res = await fetch('/api/source', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ type: 'ipcam', url: url })
                });
                const data = await res.json();
                if (data.status === 'ok') {
                    if (statusEl) statusEl.textContent = '✅ CONNECTED — STREAMING';
                } else {
                    if (statusEl) statusEl.textContent = '❌ ' + (data.message || 'CONNECTION FAILED');
                }
            } catch (e) {
                if (statusEl) statusEl.textContent = '❌ NETWORK ERROR';
            }
        });
    }

    // Video file input handler
    const videoInput = document.getElementById('video-file-input');
    if (videoInput) {
        videoInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = async () => {
                await fetch('/api/source', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        type: 'video',
                        video_data: reader.result
                    })
                });
            };
            reader.readAsDataURL(file);
        });
    }

    // ── Init Charts ─────────────────────────────────
    function initCharts() {
        const resCtx = document.getElementById('resonance-chart');
        const fftCtx = document.getElementById('fft-chart');

        if (!resCtx || !fftCtx) return;

        Chart.defaults.color = '#999aaa';
        Chart.defaults.borderColor = 'rgba(93,95,239,0.06)';
        Chart.defaults.font.family = "'JetBrains Mono', monospace";
        Chart.defaults.font.size = 10;

        resonanceChart = new Chart(resCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Global Resonance',
                    data: [],
                    borderColor: '#5D5FEF',
                    backgroundColor: 'rgba(93,95,239,0.08)',
                    borderWidth: 1.5,
                    fill: true,
                    tension: 0.3,
                    pointRadius: 0,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 0 },
                plugins: { legend: { display: false } },
                scales: {
                    x: { display: true, grid: { display: false }, ticks: { maxTicksLimit: 6, color: '#999aaa' } },
                    y: { display: true, grid: { color: 'rgba(93,95,239,0.06)' }, min: 0 }
                }
            }
        });

        fftChart = new Chart(fftCtx, {
            type: 'bar',
            data: {
                labels: [],
                datasets: [{
                    label: 'Magnitude',
                    data: [],
                    backgroundColor: 'rgba(239,93,168,0.4)',
                    borderColor: '#EF5DA8',
                    borderWidth: 1,
                    borderRadius: 2,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 0 },
                plugins: { legend: { display: false } },
                scales: {
                    x: { display: true, grid: { display: false }, title: { display: true, text: 'Hz', color: '#555568' }, ticks: { color: '#999aaa' } },
                    y: { display: true, grid: { color: 'rgba(93,95,239,0.06)' }, min: 0, max: 1 }
                }
            }
        });
    }

    // ── WebSocket Data Handler ───────────────────────
    ws.on('frame', (data) => {
        // Render camera feed with overlay
        mainCamera.renderFrame(data);

        // Update threat & VU meters
        updateThreatMeter(data.threat_level || 'NORMAL');
        updateVUMeter(data.amplitude || 0);

        // Update stat tiles
        document.getElementById('stat-freq').innerHTML = `${(data.frequency || 0).toFixed(2)}<span class="text-dim text-sm">Hz</span>`;
        document.getElementById('stat-amp').innerHTML = `${(data.amplitude || 0).toFixed(4)}<span class="text-dim text-sm">mm</span>`;
        document.getElementById('stat-joints').textContent = data.joint_count || 0;

        // Uptime
        const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
        const hrs = String(Math.floor(elapsed / 3600)).padStart(2, '0');
        const mins = String(Math.floor((elapsed % 3600) / 60)).padStart(2, '0');
        const secs = String(elapsed % 60).padStart(2, '0');
        document.getElementById('stat-uptime').textContent = `${hrs}:${mins}:${secs}`;

        // System status updates
        if (data.detected) {
            document.getElementById('ss-target').textContent = (data.class_name || 'STRUCTURE').toUpperCase();
            document.getElementById('ss-target').closest('.status-line').querySelector('.led').className = 'led green pulse';
        } else {
            document.getElementById('ss-target').textContent = 'SCANNING...';
            document.getElementById('ss-target').closest('.status-line').querySelector('.led').className = 'led amber pulse';
        }

        // Update resonance chart
        if (resonanceChart) {
            const now = new Date().toLocaleTimeString();
            resonanceChart.data.labels.push(now);
            resonanceChart.data.datasets[0].data.push(data.amplitude || 0);

            if (resonanceChart.data.labels.length > MAX_POINTS) {
                resonanceChart.data.labels.shift();
                resonanceChart.data.datasets[0].data.shift();
            }
            resonanceChart.update('none');
        }

        // Update FFT chart
        if (fftChart && data.fft_spectrum && data.fft_spectrum.length > 0) {
            fftChart.data.labels = data.fft_spectrum.map(d => d.frequency.toFixed(1));
            fftChart.data.datasets[0].data = data.fft_spectrum.map(d => d.magnitude);

            // Highlight peak
            const maxIdx = data.fft_spectrum.reduce((mi, d, i, arr) => d.magnitude > arr[mi].magnitude ? i : mi, 0);
            fftChart.data.datasets[0].backgroundColor = data.fft_spectrum.map((_, i) =>
                i === maxIdx ? 'rgba(93,95,239,0.7)' : 'rgba(239,93,168,0.3)'
            );
            fftChart.update('none');
        }
    });

    // Initialize
    initCharts();
})();
