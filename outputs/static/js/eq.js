document.querySelectorAll('.rx-eq').forEach(function (el) {
  var n = parseInt(el.dataset.bars || '36', 10);
  for (var i = 0; i < n; i++) {
    var s = document.createElement('span');
    var env = Math.sin((i / (n - 1)) * Math.PI);
    s.style.setProperty('--h', (20 + env * 75 * (0.6 + Math.random() * 0.4)).toFixed(0) + '%');
    s.style.setProperty('--d', (0.7 + Math.random() * 1.2).toFixed(2) + 's');
    s.style.setProperty('--delay', (el.dataset.mode === 'flatline' ? i * 0.02 : Math.random() * 0.8).toFixed(2) + 's');
    el.appendChild(s);
  }
});