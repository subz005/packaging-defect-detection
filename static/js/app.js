document.addEventListener('DOMContentLoaded', () => {
  const btn = document.querySelector('[data-menu]');
  const side = document.querySelector('.sidebar');
  const overlay = document.querySelector('[data-overlay]');
  if (btn && side) {
    btn.addEventListener('click', () => side.classList.toggle('open'));
  }
  if (overlay && side) {
    overlay.addEventListener('click', () => side.classList.remove('open'));
  }
  document.querySelectorAll('[data-confirm]').forEach(el => el.addEventListener('click', e => {
    if (!confirm(el.dataset.confirm)) { e.preventDefault(); }
  }));
});
