const controls=document.querySelector('#budgets'),bars=document.querySelector('#bars');
const labels=['One site','Fixed','Pilot + batch','Sequential'];
function update(B){
  const {risks,lo,hi}=data[B];
  const gain=100*(risks[1]-risks[3])/risks[1];
  const max=Math.max(...risks);
  for(const button of controls.children) button.setAttribute('aria-pressed',String(button.textContent===String(B)));
  bars.replaceChildren();
  risks.forEach((v,i)=>{
    const row=document.createElement('div');
    row.className='barrow';
    row.innerHTML='<span>'+labels[i]+'</span><div class="track"><div class="fill" style="width:'+100*v/max+'%"></div></div><b>'+v.toFixed(5)+'</b>';
    bars.append(row);
  });
  document.getElementById('change').textContent=Math.abs(gain).toFixed(2)+'%';
  document.getElementById('summary').textContent=gain>1e-7?'lower regret with sequential queries':'change from the fixed policy';
  document.getElementById('interval').textContent=hi===0&&lo===0?'Both policies have the same expected regret.':'Sequential minus fixed has a paired 95% interval of ['+lo.toFixed(6)+', '+hi.toFixed(6)+'] across 30 test years.'+(hi>=0?' The interval includes zero.':'');
}
for(const B of Object.keys(data)){
  const button=document.createElement('button');
  button.type='button';
  button.textContent=B;
  button.addEventListener('click',()=>update(B));
  controls.append(button);
}
update(8);
