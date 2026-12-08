// Drag & drop, live preview, and loading state for the upload form.
const input = document.getElementById('image');
if (input) {
  const zone = document.getElementById('dropzone');
  const preview = document.getElementById('preview');
  const text = document.getElementById('dropText');
  const form = document.getElementById('predictForm');

  function show(file) {
    if (!file) return;
    const r = new FileReader();
    r.onload = e => { preview.src = e.target.result; preview.hidden = false; text.hidden = true; };
    r.readAsDataURL(file);
  }
  input.addEventListener('change', () => show(input.files[0]));
  ['dragenter', 'dragover'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove('drag'); }));
  zone.addEventListener('drop', e => {
    if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; show(input.files[0]); }
  });
  form.addEventListener('submit', () => {
    document.getElementById('loading').hidden = false;
    document.getElementById('submitBtn').disabled = true;
  });
}
