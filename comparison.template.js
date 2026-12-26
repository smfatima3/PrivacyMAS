const controls=document.querySelector('#budgets'),bars=document.querySelector('#bars');
const reader=document.getElementById('reader');
const labels=['One site','Fixed','Pilot + batch','Sequential'];
let active=8;
function update(B){
  active=B;
  const {risks,lo,hi}=experiments[reader.value][B];
  const gain=100*(risks[1]-risks[3])/risks[1];
  const max=Math.max(...risks);
  const source=reader.value==='source';
  document.getElementById('coverage').textContent=source?
    'New York, Chicago, Seattle and Miami · 5,461 test pairs from 1995 to 2024.':
    'Boston, Atlanta, Portland and Houston · 5,467 test pairs from 1995 to 2024. '+
    (reader.value==='parser'?'The parser knows the note vocabulary.':'Each checkpoint scored 64 distinct local notes. Identical notes reuse that readout.');
  for(const button of controls.children) button.setAttribute('aria-pressed',String(button.textContent===String(B)));
  bars.replaceChildren();
  risks.forEach((v,i)=>{
    if(v===null)return;
    const row=document.createElement('div');
    row.className='barrow';
    row.innerHTML='<span>'+labels[i]+'</span><div class="track"><div class="fill" style="width:'+100*v/max+'%"></div></div><b>'+v.toFixed(5)+'</b>';
    bars.append(row);
  });
  document.getElementById('change').textContent=Math.abs(gain).toFixed(2)+'%';
  document.getElementById('summary').textContent=Math.abs(gain)<1e-7?'change from the fixed policy':(gain>0?'lower':'higher')+' regret with sequential queries';
  document.getElementById('interval').textContent=hi===0&&lo===0?'Both policies have the same expected regret.':'Sequential minus fixed has a paired 95% interval of ['+lo.toFixed(6)+', '+hi.toFixed(6)+'] across 30 test years.'+(hi>=0&&lo<=0?' The interval includes zero.':'');
}
for(const B of Object.keys(experiments.source)){
  const button=document.createElement('button');
  button.type='button';
  button.textContent=B;
  button.addEventListener('click',()=>update(B));
  controls.append(button);
}
reader.addEventListener('change',()=>update(active));
update(8);
