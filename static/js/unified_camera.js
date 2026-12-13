(() => {
  'use strict';

  let stream = null;
  let facingMode = 'environment';
  let autoTimer = null;
  let scanBusy = false;
  let nativeDataUrl = null;

  const byId = id => document.getElementById(id);
  const setText = (id, value) => { const el = byId(id); if (el) el.textContent = value; };
  const hasCameraComponent = () => Boolean(document.querySelector('[data-unified-camera]'));

  function isIOS() {
    return /iPad|iPhone|iPod/.test(navigator.userAgent) ||
      (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  }

  function isMobile() {
    return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  }

  function isLocalhost() {
    return ['localhost', '127.0.0.1', '::1'].includes(window.location.hostname);
  }

  function liveApiAvailable() {
    return Boolean(window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  function updateDiagnostics() {
    const mode = liveApiAvailable() ? 'live WebRTC ready' : (isMobile() ? 'native capture fallback' : 'HTTPS required');
    setText('qcCameraDiagnostic', `Connection: ${window.location.protocol}//${window.location.host} · Secure context: ${window.isSecureContext ? 'yes' : 'no'} · Camera mode: ${mode}`);
    const notice = byId('qcSecureNotice');
    if (notice) notice.style.display = (!liveApiAvailable() && !isLocalhost()) ? 'block' : 'none';
  }

  function setPermission(label, ok = false) {
    setText('qcPermissionLabel', label);
    const dot = byId('qcPermissionDot');
    if (dot) dot.classList.toggle('local', !ok);
  }

  async function fetchNextBatch() {
    const product = byId('qcProductType')?.value || 'Unknown Product';
    const target = byId('qcBatchId');
    if (!target) return;
    target.value = 'Generating...';
    try {
      const response = await fetch(`/api/next-batch?product_type=${encodeURIComponent(product)}`, { cache: 'no-store' });
      const data = await response.json();
      target.value = data.batch_id || 'AUTO-BATCH';
    } catch (_) {
      target.value = `AUTO-${Date.now()}`;
    }
  }

  function stopCamera(updateStatus = true) {
    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
    }
    const video = byId('qcVideo');
    if (video) {
      try { video.pause(); } catch (_) {}
      video.srcObject = null;
      video.style.display = '';
    }
    if (!nativeDataUrl) byId('qcCameraPlaceholder')?.classList.remove('hidden');
    if (updateStatus) {
      setPermission('Camera stopped', false);
      setText('qcLiveStatus', 'Camera stopped.');
    }
  }

  function openNativeCamera(reason = '') {
    stopCamera(false);
    const input = byId('qcNativeCameraInput');
    if (!input) return false;
    if (reason) setText('qcLiveStatus', reason);
    setPermission('Native camera mode', true);
    input.value = '';
    input.click();
    return true;
  }

  async function getStreamWithFallbacks() {
    const candidates = [
      { audio: false, video: { facingMode: { exact: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } } },
      { audio: false, video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } } },
      { audio: false, video: { width: { ideal: 1280 }, height: { ideal: 720 } } },
      { audio: false, video: true }
    ];
    let lastError;
    for (const constraints of candidates) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (error) {
        lastError = error;
        if (['NotAllowedError', 'SecurityError'].includes(error.name)) break;
      }
    }
    throw lastError || new Error('No compatible camera stream was found.');
  }

  function cameraErrorMessage(error) {
    if (!window.isSecureContext) return 'Live preview is blocked on this HTTP address.';
    if (!navigator.mediaDevices?.getUserMedia) return 'This browser does not expose the live camera API.';
    if (!error) return 'Camera could not be opened.';
    if (['NotAllowedError', 'SecurityError'].includes(error.name)) return 'Camera permission was denied. Allow Camera in the browser site settings and try again.';
    if (['NotFoundError', 'DevicesNotFoundError'].includes(error.name)) return 'No camera was found on this device.';
    if (['NotReadableError', 'TrackStartError'].includes(error.name)) return 'The camera is being used by another app. Close it and try again.';
    if (['OverconstrainedError', 'ConstraintNotSatisfiedError'].includes(error.name)) return 'The requested camera is unavailable. Trying native capture instead.';
    return error.message || `Camera error: ${error.name || 'unknown'}`;
  }

  async function startCamera() {
    updateDiagnostics();

    // Browser camera APIs are intentionally disabled on LAN HTTP by Android/iOS.
    // Do not leave the button in a dead-end state: launch native capture instead.
    if (!liveApiAvailable()) {
      const reason = window.isSecureContext
        ? 'Live camera API is unavailable in this browser. Opening the device camera instead…'
        : 'Live preview requires trusted HTTPS on mobile. Opening the device camera instead…';
      openNativeCamera(reason);
      return false;
    }

    stopCamera(false);
    nativeDataUrl = null;
    const nativePreview = byId('qcNativePreview');
    if (nativePreview) nativePreview.style.display = 'none';
    setPermission('Waiting for camera permission', false);
    setText('qcLiveStatus', 'Choose Allow when the browser asks for camera permission…');

    try {
      stream = await getStreamWithFallbacks();
      const video = byId('qcVideo');
      if (!video) throw new Error('Camera preview element is missing.');
      video.muted = true;
      video.autoplay = true;
      video.playsInline = true;
      video.setAttribute('playsinline', '');
      video.setAttribute('webkit-playsinline', '');
      video.srcObject = stream;

      await new Promise((resolve, reject) => {
        const timeout = setTimeout(resolve, 3500);
        video.onloadedmetadata = () => { clearTimeout(timeout); resolve(); };
        video.onerror = () => { clearTimeout(timeout); reject(new Error('Camera preview could not be loaded.')); };
      });

      try {
        await video.play();
      } catch (playError) {
        // Some iOS versions require another direct tap on the video.
        video.addEventListener('click', () => video.play().catch(() => {}), { once: true });
        setText('qcLiveStatus', 'Camera permission allowed. Tap the video once to start the preview.');
      }

      byId('qcCameraPlaceholder')?.classList.add('hidden');
      const settings = stream.getVideoTracks()[0]?.getSettings?.() || {};
      setPermission('Camera ready', true);
      setText('qcLiveStatus', `Live camera ready${settings.facingMode ? ` · ${settings.facingMode}` : ''}. Point it at a package.`);
      return true;
    } catch (error) {
      const message = cameraErrorMessage(error);
      setPermission('Live camera unavailable', false);
      setText('qcLiveStatus', `${message} Opening native camera…`);
      if (isMobile()) openNativeCamera(`${message} Native camera opened as fallback.`);
      return false;
    }
  }

  async function switchCamera() {
    facingMode = facingMode === 'environment' ? 'user' : 'environment';
    if (liveApiAvailable()) await startCamera();
    else openNativeCamera('Live switching needs HTTPS. Opening the phone camera instead…');
  }

  function captureCurrentFrame() {
    if (nativeDataUrl && !stream) return nativeDataUrl;
    const video = byId('qcVideo');
    const canvas = byId('qcCanvas');
    if (!video || !canvas || !stream || video.readyState < 2) throw new Error('Camera preview is not ready yet.');
    const sourceWidth = video.videoWidth || 1280;
    const sourceHeight = video.videoHeight || 720;
    const scale = Math.min(1, 1280 / sourceWidth);
    canvas.width = Math.max(1, Math.round(sourceWidth * scale));
    canvas.height = Math.max(1, Math.round(sourceHeight * scale));
    const context = canvas.getContext('2d');
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.88);
  }

  function payload(image) {
    return {
      image,
      engine: 'auto',
      conf: parseFloat(byId('qcConfidence')?.value || '0.35'),
      product_type: byId('qcProductType')?.value || 'Unknown Product',
      batch_id: byId('qcBatchId')?.value || '',
      expected_barcode: '',
      expected_keywords: '',
      source_type: stream ? 'browser_camera' : 'native_camera_capture'
    };
  }

  async function inspectImage(image) {
    if (!image || scanBusy) return;
    scanBusy = true;
    setText('qcLiveStatus', 'Inspecting the current camera frame…');
    try {
      const response = await fetch('/api/detect-frame', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload(image))
      });
      const data = await response.json().catch(() => ({ status: 'ERROR', error: 'Inspection response could not be read.' }));
      renderResult(data);
    } catch (error) {
      setText('qcLiveStatus', error.message || 'Could not send the camera frame to the inspection API.');
    } finally {
      scanBusy = false;
    }
  }

  async function scanOnce() {
    if (!stream && !nativeDataUrl) {
      const started = await startCamera();
      if (!started) return;
    }
    try {
      await inspectImage(captureCurrentFrame());
    } catch (error) {
      setText('qcLiveStatus', error.message || 'Could not capture a frame.');
    }
  }

  async function startAutoInspection() {
    if (!liveApiAvailable()) {
      openNativeCamera('Continuous live scanning requires HTTPS. Capture one product photo instead.');
      return;
    }
    if (!stream) {
      const started = await startCamera();
      if (!started) return;
    }
    if (autoTimer) clearInterval(autoTimer);
    await scanOnce();
    const interval = Math.max(1200, parseInt(byId('qcInterval')?.value || '1800', 10));
    autoTimer = setInterval(scanOnce, interval);
    setText('qcLiveStatus', 'Automatic camera inspection is running.');
  }

  function normaliseImage(file) {
    return new Promise((resolve, reject) => {
      const objectUrl = URL.createObjectURL(file);
      const image = new Image();
      image.onload = () => {
        try {
          const canvas = byId('qcCanvas') || document.createElement('canvas');
          const width = image.naturalWidth || image.width;
          const height = image.naturalHeight || image.height;
          const scale = Math.min(1, 1600 / Math.max(width, height));
          canvas.width = Math.max(1, Math.round(width * scale));
          canvas.height = Math.max(1, Math.round(height * scale));
          canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
          URL.revokeObjectURL(objectUrl);
          resolve(canvas.toDataURL('image/jpeg', 0.9));
        } catch (error) {
          URL.revokeObjectURL(objectUrl);
          reject(error);
        }
      };
      image.onerror = () => {
        URL.revokeObjectURL(objectUrl);
        reject(new Error('The captured image format could not be decoded.'));
      };
      image.src = objectUrl;
    });
  }

  async function handleNativeCapture(file) {
    if (!file) return;
    stopCamera(false);
    try {
      nativeDataUrl = await normaliseImage(file);
      const preview = byId('qcNativePreview');
      const video = byId('qcVideo');
      if (video) video.style.display = 'none';
      if (preview) {
        preview.src = nativeDataUrl;
        preview.style.display = 'block';
      }
      byId('qcCameraPlaceholder')?.classList.add('hidden');
      setPermission('Photo captured', true);
      setText('qcLiveStatus', 'Photo captured. Running inspection…');
      await inspectImage(nativeDataUrl);
    } catch (error) {
      setPermission('Capture failed', false);
      setText('qcLiveStatus', error.message || 'Could not process the captured image.');
    }
  }

  async function resetCounter() {
    try { await fetch('/api/reset-live-counter', { method: 'POST' }); } catch (_) {}
    ['qcTotal', 'qcPass', 'qcFail', 'qcDefects'].forEach(id => setText(id, '0'));
  }

  function safeText(value) {
    return String(value ?? '').replace(/[&<>'"]/g, char => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', "'":'&#39;', '"':'&quot;' }[char]));
  }

  function renderResult(data) {
    const outputImage = byId('qcAnnotatedFrame');
    const list = byId('qcDetections');
    if (data.annotated_data_url && outputImage) outputImage.src = data.annotated_data_url;

    if (data.status === 'ERROR') {
      setPermission('Inspection error', false);
      setText('qcLiveStatus', data.error || 'Inspection failed.');
      if (list) list.innerHTML = `<div class="result-item"><b>Inspection Error</b><br><small>${safeText(data.error || 'Could not inspect this frame.')}</small></div>`;
      return;
    }

    setPermission('Camera and inspection ready', true);
    setText('qcLiveStatus', `${data.status || 'UNKNOWN'} · Batch ${data.batch_id || ''} · ${data.inference_ms || 0} ms`);
    setText('qcTotal', data.live_total_count || 0);
    setText('qcPass', data.live_pass_count || 0);
    setText('qcFail', data.live_fail_count || 0);
    setText('qcDefects', data.live_defect_count || 0);

    if (!list) return;
    list.innerHTML = '';
    const detections = data.detections || [];
    if (!detections.length) {
      list.innerHTML = '<div class="result-item"><b>No Defect</b><br><small>The product passed inspection and was logged.</small></div>';
      return;
    }
    detections.forEach(item => {
      const card = document.createElement('div');
      card.className = 'result-item';
      card.innerHTML = `<b>${safeText(item.defect_type || item.class_name || 'Defect')}</b><br><span class="muted">${safeText(item.severity || '')} · ${Math.round((item.confidence || 0) * 100)}% confidence</span><br><small>${safeText(item.recommendation || '')}</small>`;
      list.appendChild(card);
    });
  }

  function bind() {
    if (!hasCameraComponent()) return;
    updateDiagnostics();
    byId('qcProductType')?.addEventListener('change', fetchNextBatch);
    byId('qcUseCameraBtn')?.addEventListener('click', startCamera);
    byId('qcCapturePhotoBtn')?.addEventListener('click', () => openNativeCamera('Opening the device camera…'));
    byId('qcSwitchCameraBtn')?.addEventListener('click', switchCamera);
    byId('qcScanBtn')?.addEventListener('click', scanOnce);
    byId('qcAutoBtn')?.addEventListener('click', startAutoInspection);
    byId('qcNewBatchBtn')?.addEventListener('click', fetchNextBatch);
    byId('qcStopBtn')?.addEventListener('click', () => stopCamera(true));
    byId('qcResetBtn')?.addEventListener('click', resetCounter);
    byId('qcNativeCameraInput')?.addEventListener('change', event => handleNativeCapture(event.target.files?.[0]));
    fetchNextBatch();

    // Do not auto-prompt on iPhone. Android/desktop secure browsers may start on page load.
    if (liveApiAvailable() && !isIOS()) {
      startCamera().catch(() => {});
    } else if (!liveApiAvailable()) {
      setText('qcLiveStatus', isMobile()
        ? 'Tap Use Camera. On this connection it will open your phone camera directly.'
        : 'Open this page through HTTPS or use localhost to enable live camera preview.');
    }
  }

  document.addEventListener('DOMContentLoaded', bind);
  window.addEventListener('pagehide', () => stopCamera(false));
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && autoTimer) { clearInterval(autoTimer); autoTimer = null; }
  });
})();
