// Optional smoke test with Node 22+ and headless Chrome.
const {spawn}=require('node:child_process');
const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {pathToFileURL}=require('node:url');
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'nas-check-'));
const chrome=spawn(process.env.CHROME_BIN||'C:/Program Files/Google/Chrome/Application/chrome.exe',
  ['--headless=new','--disable-gpu','--no-first-run','--disable-background-networking',
   '--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{windowsHide:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function run(){
  console.log('Opening headless Chrome');
  chrome.stderr.on('data',buf=>{if(String(buf).includes('FATAL'))console.error(String(buf))});
  const file=path.join(profile,'DevToolsActivePort');
  for(let i=0;i<100&&!fs.existsSync(file);i++)await sleep(100);
  const port=fs.readFileSync(file,'utf8').split('\n')[0].trim();
  const targets=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  const ws=new WebSocket(targets.find(x=>x.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
  let id=0;
  const tasks=new Map();
  ws.onmessage=e=>{
    const msg=JSON.parse(e.data);
    if(msg.id)tasks.get(msg.id)(msg.result);
    if(msg.method==='Runtime.exceptionThrown')console.error(msg.params.exceptionDetails.exception.description);
  };
  const call=(method,params={})=>new Promise((resolve,reject)=>{
    const timeout=setTimeout(()=>reject(Error('Timeout '+method)),10000);
    tasks.set(++id,result=>{clearTimeout(timeout);resolve(result)});
    ws.send(JSON.stringify({id,method,params}));
  });
  try{
    await call('Runtime.enable');
    await call('Emulation.setDeviceMetricsOverride',{width:1366,height:900,deviceScaleFactor:1,mobile:false});
    await call('Page.navigate',{url:pathToFileURL(path.join(__dirname,'index.html')).href});
    const evaluate=async expression=>{
      const out=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
      if(out.exceptionDetails)throw Error(out.exceptionDetails.exception.description);
      console.log(out.result.value);
      return out.result.value;
    };
    await sleep(650);
    if(process.env.NAS_SCREENSHOT){
      const shot=await call('Page.captureScreenshot',{format:'png'});
      fs.writeFileSync(process.env.NAS_SCREENSHOT,Buffer.from(shot.data,'base64'));
    }
    await evaluate(`
      const q=s=>document.querySelector(s), count=s=>document.querySelectorAll(s).length;
      const check=(v,msg)=>{if(!v)throw Error(msg)};
      const click=s=>q(s).click(), goto=i=>click('[data-page="'+i+'"]');
      function change(s,v,event='change'){q(s).value=v;q(s).dispatchEvent(new Event(event,{bubbles:true}))}
      check(runs.length===4&&!runs.some(r=>r.name.includes('Surrogate')),'no surrogate');
      check(pages.length===4&&!pages.includes('Kiến trúc')&&!q('#metric'),'no arch tab or convergence');
      check(count('.point')===80,'initial');
      click('#reset');click('#next');check(count('.point')===4,'next');
      change('#time',60,'input');check(count('.point')===240,'full');
      click('#only');check(count('.point')===30,'fronts');
      change('#axis','3');click('[data-rotate]');
      goto(1);
      let offspring=0, genStepsChecked=0;
      runs.forEach((run,i)=>{
        click('[data-focus="'+i+'"]');
        for(let g=0;g<6;g++){
          click('[data-gen="'+g+'"]');
          const stepBtns=[...document.querySelectorAll('[data-algostep]')];
          check(stepBtns.length>=2,'steps '+i+' g'+g);
          stepBtns.forEach((_,s)=>{
            click('[data-algostep="'+s+'"]');
            check(!!q('.simBox .formula'),'formula '+i+' g'+g+' s'+s);
            genStepsChecked++;
          });
        }
        run.rows.forEach(x=>{
          seek(x.n);
          const expected=i!==1&&x.n>10;
          check(!!q('.family')===expected,'family '+x.id);
          if(!expected)return;
          offspring++;
          const f=x.family,parents=f.parents.map(n=>genes(run.rows[n-1]));
          const cells=[...document.querySelectorAll('.genes .mix td')];
          check(cells.length===13&&cells.every((td,j)=>Number(td.innerText)===parents[f.mask[j]??0][j]),'mix '+x.id);
          check(count('.genes .child td')===13,'child '+x.id);
        });
      });
      check(offspring===150,'offspring count '+offspring);
      check(genStepsChecked>60,'gen steps checked '+genStepsChecked);
      click('#animateGenes');check(q('.illustrate'),'animation');
      check(count('.tiles button')===60,'lab');
      goto(2);check(q('tbody').innerText.includes('0.94283'),'hardware');
      change('[data-limit="p"]',0,'input');check(!count('tbody tr'),'empty limit');
      click('#defaults');goto(3);check(count('tbody tr')===30,'all tests');
      [5,7,10,8].forEach((n,i)=>{change('#filter',i);check(count('tbody tr')===n&&count('.point')===n,'test '+i)});
      click('[data-detail]');check(q('dialog').open,'dialog');click('#close');
      change('#score',0);change('#axis','p');goto(0);click('#reset');change('#speed','10×');click('#play');
      new Promise(resolve=>setTimeout(()=>{stop();resolve('Played '+step+' steps · checked '+genStepsChecked+' gen steps')},550))
    `);
    for(const tab of [0,3]){
      const point=await evaluate(`goto(${tab});change('#axis','3');click('#home3d');
        q('.orbit').scrollIntoView({block:'center'});
        function position(){const b=[...document.querySelectorAll('.point')].at(-1).getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2}}
        position()`);
      const mouse=(type,pos)=>call('Input.dispatchMouseEvent',{type,...pos,button:'left',buttons:type==='mouseReleased'?0:1,clickCount:1});
      const end={x:point.x+80,y:point.y+40};
      await mouse('mousePressed',point);
      await mouse('mouseMoved',end);
      await mouse('mouseReleased',end);
      await sleep(80);
      const rotated=await evaluate(`check(!drag&&!picked&&!q('dialog').open,'unintentional selection');
        check(camera.angle!==home.angle&&camera.tilt!==home.tilt,'rotation');
        check(Math.abs(position().x-${point.x})>0.1||Math.abs(position().y-${point.y})>0.1,'projection');position()`);
      await mouse('mousePressed',rotated);
      await mouse('mouseReleased',rotated);
      await evaluate(`check(picked&&q('dialog').open===(page===3),'select after drag');if(page===3)click('#close');click('#home3d');check(camera.angle===home.angle,'reset')`);
    }
    await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:false});
    await evaluate(`check(step>0,'play');[0,1,2,3].map(i=>{goto(i);check(document.documentElement.scrollWidth<=390,'overflow tab '+i+' width '+document.documentElement.scrollWidth);return document.documentElement.scrollWidth})`);
  }finally{ws.close()}
}
run().catch(err=>{console.error(err);process.exitCode=1}).finally(()=>{
  const cleanup=()=>fs.rmSync(profile,{recursive:true,force:true,maxRetries:5});
  if(chrome.exitCode!==null)cleanup();
  else {chrome.once('exit',cleanup);chrome.kill()}
});
