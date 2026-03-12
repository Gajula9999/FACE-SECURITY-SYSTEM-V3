const socket = io();

let audioContext = null;

function playBuzzer() {
  if (!audioContext) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
  }
  const oscillator = audioContext.createOscillator();
  const gainNode = audioContext.createGain();
  
  oscillator.type = 'sawtooth';
  oscillator.frequency.setValueAtTime(220, audioContext.currentTime);
  gainNode.gain.setValueAtTime(0.7, audioContext.currentTime);
  
  oscillator.connect(gainNode);
  gainNode.connect(audioContext.destination);
  
  oscillator.start();
  setTimeout(() => oscillator.stop(), 700);
}

socket.on('video_frame', (data) => {
  document.getElementById('video').src = 'data:image/jpeg;base64,' + data;
});

socket.on('update_panel', (students) => {
  const panel = document.getElementById('active-panel');
  let html = '';

  if (Object.keys(students).length === 0) {
    html = '<p class="text-muted text-center mt-4">No one detected yet</p>';
  } else {
    Object.keys(students).forEach(id => {
      const s = students[id];
      const color = s.access === 'PERMITTED' ? 'success' : 'danger';
      html += `
        <div class="border p-3 mb-3 rounded ${s.access !== 'PERMITTED' ? 'red-flash' : ''}">
          <h5 class="text-${color}">ID: ${id}</h5>
          <p><strong>Name:</strong> ${s.name}</p>
          <p><strong>Course:</strong> ${s.course}</p>
          <p><strong>Period:</strong> ${s.period}</p>
          <p class="fw-bold text-${color}">ACCESS: ${s.access}</p>
          <small class="text-muted">Reason: ${s.reason}</small>
        </div>`;
    });
  }
  panel.innerHTML = html;
});

socket.on('log_event', (entry) => {
  const tbody = document.querySelector('#log-table tbody');
  const row = document.createElement('tr');
  row.innerHTML = `
    <td>${entry.time}</td>
    <td>${entry.id}</td>
    <td>${entry.name}</td>
    <td class="${entry.access === 'PERMITTED' ? 'text-success' : 'text-danger fw-bold'}">${entry.access}</td>
    <td>${entry.reason}</td>`;
  tbody.prepend(row);

  if (entry.access !== 'PERMITTED') {
    playBuzzer();
  }
});

socket.on('connect', () => {
  console.log('Connected to server');
});