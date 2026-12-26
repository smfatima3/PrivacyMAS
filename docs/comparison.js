const data={
  "1": {
    "risks": [
      0.32680827687236974,
      0.32680827687236974,
      0.32680827687236974,
      0.32680827687236974
    ],
    "lo": 0.0,
    "hi": 0.0
  },
  "2": {
    "risks": [
      0.29280752248304937,
      0.2922065864512635,
      0.2922065864512635,
      0.2922065864512635
    ],
    "lo": 0.0,
    "hi": 0.0
  },
  "4": {
    "risks": [
      0.25739149851111304,
      0.22844317452403232,
      0.2262450466073544,
      0.2262450466073544
    ],
    "lo": -0.00444117612841256,
    "hi": 4.492029505752957e-05
  },
  "8": {
    "risks": [
      0.2399130157265227,
      0.12937432817554692,
      0.1201150201542753,
      0.11575305308906561
    ],
    "lo": -0.01721448411002246,
    "hi": -0.01002806606294114
  },
  "12": {
    "risks": [
      0.23961371959413608,
      0.06775354591522677,
      0.0612256631478453,
      0.05817110099425085
    ],
    "lo": -0.011072953213640586,
    "hi": -0.008091936628311062
  },
  "16": {
    "risks": [
      0.23960823275078844,
      0.03628561742768481,
      0.0339797422268899,
      0.03149097435288014
    ],
    "lo": -0.007246824222782807,
    "hi": -0.002342461926827292
  }
};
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
