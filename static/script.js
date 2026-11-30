document.getElementById('f').addEventListener('submit',async e=>{e.preventDefault();
const r=await fetch('/predict',{method:'POST',body:new FormData(e.target)});
const d=await r.json();document.getElementById('result').textContent=
d.error?d.error:(d.note?d.note:`Result: ${d.label} (confidence ${d.confidence})`);});
