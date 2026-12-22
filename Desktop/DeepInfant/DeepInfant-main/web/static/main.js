const form = document.getElementById('uploadForm');
const fileInput = document.getElementById('fileInput');
const result = document.getElementById('result');
const labelBadge = document.getElementById('labelBadge');
const confText = document.getElementById('confText');
const confBar = document.getElementById('confBar');
const player = document.getElementById('player');
const errorEl = document.getElementById('error');
const statusEl = document.getElementById('status');

// ===== existing upload handler (unchanged logic for chosen files) =====
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (errorEl) errorEl.classList.add('d-none');
  if (result) result.classList.add('d-none');
  if (statusEl) { statusEl.classList.remove('d-none'); statusEl.textContent = 'Preparing upload...'; }
  disableControls(true);

  const file = fileInput.files[0];
  if (!file) { alert('Please select an audio file.'); disableControls(false); return; }

  await uploadAndShowResult(file);
});

// ===== Microphone recording support =====
const startBtn = document.getElementById('startRec');
const stopBtn = document.getElementById('stopRec');
const recStatus = document.getElementById('recStatus');
const recTimer = document.getElementById('recTimer');
let mediaRecorder = null;
let recChunks = [];
let recTimerInterval = null;
let recStartTime = 0;
const MAX_RECORD_MS = 7000; // 7 seconds

startBtn.addEventListener('click', async () => {
  if (errorEl) errorEl.classList.add('d-none');
  if (result) result.classList.add('d-none');
  if (statusEl) { statusEl.classList.remove('d-none'); statusEl.textContent = 'Preparing microphone...'; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    recChunks = [];

    mediaRecorder.ondataavailable = (e) => recChunks.push(e.data);
    mediaRecorder.onstop = async () => {
      // Stop tracks
      stream.getTracks().forEach(t => t.stop());

      const blob = new Blob(recChunks, { type: 'audio/webm' });

      // Convert to WAV in-browser for compatibility
      try {
        const wavBlob = await convertBlobToWav(blob);
        const file = new File([wavBlob], 'recording.wav', { type: 'audio/wav' });
        // show player
        if (player) player.src = URL.createObjectURL(file);
        await uploadAndShowResult(file);
      } catch (err) {
        if (errorEl) { errorEl.textContent = 'Failed to process recording: ' + err.message; errorEl.classList.remove('d-none'); }
      }
    };

    mediaRecorder.start();
    startRecordingTimer();

    startBtn.disabled = true; stopBtn.disabled = false;
    if (recStatus) recStatus.classList.remove('d-none');

    // auto-stop after MAX_RECORD_MS
    setTimeout(() => { if (mediaRecorder && mediaRecorder.state === 'recording') mediaRecorder.stop(); }, MAX_RECORD_MS);
  } catch (err) {
    if (errorEl) { errorEl.textContent = 'Could not access microphone: ' + err.message; errorEl.classList.remove('d-none'); }
    if (statusEl) statusEl.classList.add('d-none');
  }
});

stopBtn.addEventListener('click', () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') mediaRecorder.stop();
  stopRecordingTimer();
  startBtn.disabled = false; stopBtn.disabled = true; if (recStatus) recStatus.classList.add('d-none');
});

function startRecordingTimer() {
  recStartTime = Date.now();
  recTimerInterval = setInterval(() => {
    const d = Math.min(Date.now() - recStartTime, MAX_RECORD_MS);
    const s = Math.floor(d / 1000).toString().padStart(2,'0');
    const ms = Math.floor((d % 1000) / 10).toString().padStart(2,'0');
    recTimer.textContent = `${s}:${ms}`;
  }, 100);
}

function stopRecordingTimer() {
  clearInterval(recTimerInterval);
  recTimer.textContent = '00:00';
}

async function convertBlobToWav(blob) {
  // Decode audio data and re-encode as 16-bit PCM WAV
  const arrayBuffer = await blob.arrayBuffer();
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

  // Use first channel or mixdown
  const numChannels = audioBuffer.numberOfChannels;
  const sampleRate = audioBuffer.sampleRate;
  const length = audioBuffer.length;
  const channelData = new Float32Array(length);
  for (let ch=0; ch<numChannels; ch++) {
    const data = audioBuffer.getChannelData(ch);
    for (let i=0;i<length;i++) channelData[i] += data[i] / numChannels;
  }

  // Convert float32 to 16-bit PCM
  const wavBuffer = encodeWAV(channelData, sampleRate, 1);
  return new Blob([wavBuffer], { type: 'audio/wav' });
}

function encodeWAV(samples, sampleRate, numChannels) {
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
  const view = new DataView(buffer);

  /* RIFF identifier */ writeString(view, 0, 'RIFF');
  /* file length */ view.setUint32(4, 36 + samples.length * bytesPerSample, true);
  /* RIFF type */ writeString(view, 8, 'WAVE');
  /* format chunk identifier */ writeString(view, 12, 'fmt ');
  /* format chunk length */ view.setUint32(16, 16, true);
  /* sample format (raw) */ view.setUint16(20, 1, true);
  /* channel count */ view.setUint16(22, numChannels, true);
  /* sample rate */ view.setUint32(24, sampleRate, true);
  /* byte rate (sampleRate * blockAlign) */ view.setUint32(28, sampleRate * blockAlign, true);
  /* block align (channel count * bytes/sample) */ view.setUint16(32, blockAlign, true);
  /* bits per sample */ view.setUint16(34, 16, true);
  /* data chunk identifier */ writeString(view, 36, 'data');
  /* data chunk length */ view.setUint32(40, samples.length * bytesPerSample, true);

  // write the PCM samples
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return view;
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

// upload function reused by both file input and recorder
async function uploadAndShowResult(file) {
  const fd = new FormData();
  fd.append('file', file, file.name || 'recording.wav');

  try {
    // Use XMLHttpRequest to get upload progress events
    if (statusEl) statusEl.textContent = 'Uploading...';
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/predict');

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        statusEl.textContent = `Uploading... ${pct}%`;
      }
    };

    const resp = await new Promise((resolve, reject) => {
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.responseText);
        else reject(new Error(`Server returned ${xhr.status}`));
      };
      xhr.onerror = () => reject(new Error('Network error'));
      xhr.send(fd);
    });

    if (statusEl) statusEl.textContent = 'Processing...';
    const data = JSON.parse(resp);

    // display prediction using new layout (badge, conf text, progress bar)
    const label = data.label || 'Unknown';
    const confidence = typeof data.confidence === 'number' ? data.confidence : 0;
    if (labelBadge) labelBadge.textContent = label;
    if (confText) confText.textContent = `Confidence: ${(confidence * 100).toFixed(1)}%`;
    if (confBar) confBar.style.width = `${Math.round(confidence * 100)}%`;

    // Render remedies (allow fallback when missing)
    const remediesList = document.getElementById('remediesList');
    if (remediesList) {
      remediesList.innerHTML = '';

      // Normalize remedies into an array
      let remediesArr = [];
      if (Array.isArray(data.remedies)) {
        remediesArr = data.remedies;
      } else if (typeof data.remedies === 'string' && data.remedies.length > 0) {
        remediesArr = [data.remedies];
      }

      if (remediesArr.length === 0) {
        // show friendly fallback when server didn't return remedies
        const li = document.createElement('li');
        li.className = 'list-group-item bg-light border-0 text-muted';
        li.textContent = 'No suggested remedies available.';
        remediesList.appendChild(li);
      } else {
        remediesArr.forEach((remedy, index) => {
          const li = document.createElement('li');
          li.className = 'list-group-item bg-light border-0';
          const badge = document.createElement('span');
          badge.className = 'badge bg-info me-2';
          badge.textContent = (index + 1).toString();
          li.appendChild(badge);
          const txt = document.createTextNode(remedy);
          li.appendChild(txt);
          remediesList.appendChild(li);
        });
      }
    }

    // show audio
    if (player) player.src = URL.createObjectURL(file);
    if (result) result.classList.remove('d-none');
    if (statusEl) { statusEl.textContent = 'Done'; setTimeout(()=> statusEl.classList.add('d-none'), 1500); }
  } catch (err) {
    if (errorEl) { errorEl.textContent = err.message; errorEl.classList.remove('d-none'); }
    if (statusEl) statusEl.textContent = 'Error';
  } finally {
    if (startBtn) startBtn.disabled = false; if (stopBtn) stopBtn.disabled = true; if (recStatus) recStatus.classList.add('d-none'); stopRecordingTimer();
    disableControls(false);
  }
}

function disableControls(disabled) {
  const up = document.getElementById('uploadBtn'); if (up) up.disabled = disabled;
  if (startBtn) startBtn.disabled = disabled;
  if (stopBtn) stopBtn.disabled = disabled;
}

// small entrance animation: add `.in` to elements with `.fade-up` after load
document.addEventListener('DOMContentLoaded', () => {
  const items = document.querySelectorAll('.fade-up');
  items.forEach((el, i) => setTimeout(() => el.classList.add('in'), 120 + i * 80));
});