'use strict';
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const assert = require('node:assert/strict');
const {performance} = require('node:perf_hooks');
// Exercise the checked-in game logic with inert drawing and input surfaces.
const file = path.resolve(__dirname, 'index.html');
const html = fs.readFileSync(file, 'utf8');
// The simulated controls below cannot detect missing controls in the real page.
assert.match(html, /<\/style>[\s\S]*<body\b/i, 'Close the style block before the game body');
for (const id of ['cv', 'bTrain', 'bRace', 'trackSel']) {
  assert.ok(html.includes(`id="${id}"`), `Missing game element #${id}`);
}
const script = html.match(/<script>([\s\S]*?)<\/script>/i);
assert.ok(script, 'Missing inline game script');
const source = script[1];
assert.equal(source.match(/function\s+draw2D\s*\(/g)?.length, 1, 'Expected one 2D renderer');
const noop = () => {};
function setup() {
  const callbacks = {};
  const defaults = {name:'Blaze',color:'#f08c2e',trackSel:'speedway',cam:'chase',speed:'3',lr:'0.15',bonus:'0.3',top:'6'};
  const nodes = new Map();
  const ctx = new Proxy({
    createRadialGradient: () => ({addColorStop: noop}),
    createLinearGradient: () => ({addColorStop: noop}),
    measureText: s=>({width:String(s).length*8}),
  },{get:(t,k)=>t[k]??noop});
  function el(tag,id) {
    return {
      id,tagName:tag.toUpperCase(),nodeName:tag.toUpperCase(),value:defaults[id]??'',
      type:tag==='input'?'text':'',width:1000,height:700,getContext:()=>ctx, children:[], innerHTML:'',
      set textContent(text){ this.content=text; this.children=[]; },
      get textContent(){ return this.content || ''; },
      addEventListener(name,fn){this['on'+name]=fn}, append(...items){this.children.push(...items)}, appendChild:noop,
      replaceChildren(...items){this.children=items},style:{},
      matches(s){return s.toLowerCase().includes(tag)},closest(s){return this.matches(s)?this:null},
      blur(){document.activeElement = document.body}, focus(){document.activeElement=this},
    }
  }
  const document={body:el('body','body'), querySelectorAll:()=>[],createElement:tag=>el(tag,''),
    getElementById(id){
      if(!nodes.has(id)) nodes.set(id,el(/^(name|lr|bonus|top)$/.test(id)?'input':/^(speed|color|cam|trackSel)$/.test(id)?'select':id.startsWith('b')?'button':'div',id));
      return nodes.get(id)
    },
  };
  document.activeElement=document.body;
  const math = Object.create(Math); let seed=440; math.random=()=>((seed=(seed*16807)%2147483647)/2147483647);
  const context={document,Math:math,performance,console,requestAnimationFrame:noop,
    addEventListener:(name,fn)=>(callbacks[name]??=[]).push(fn),
    emit(type,key,id){
      const target=id?document.getElementById(id):document.body; target.focus();
      let prevented=false;
      const e={key,code:key===' '?'Space':key.length===1?'Key'+key.toUpperCase():key,target,preventDefault(){prevented=true}};
      for(const f of (callbacks[type]||[])) f(e);
      return prevented;
    },
  };
  context.window = context;
  vm.createContext(context);
  vm.runInContext(source,context,{timeout:2000});
  return code=>vm.runInContext(code,context,{timeout:10000});
}
const train = "$('bTrain').onclick(); trainSteps(5,0);";
const race = train + "$('bRace').onclick(); raceTick();";
const tests = {
  'best lap belongs to the selected track':train+"drv.best.speedway=5.1;updateText();const saved=$('tiles').innerHTML.includes('5.10s');$('trackSel').value='twister';$('trackSel').onchange();updateText();saved&&!$('tiles').innerHTML.includes('5.10s')",
  'offline 2D on startup' :"draw(); track.name==='speedway' && !V3.ok && mode==='idle'",
  'empty garage stays idle': "$('bRace').onclick(); mode==='idle' && !race",
  'learning updates Q and episode count':train+"trainSteps(300,0); draw(); updateText(); drv.episodes>0 && drv.Q.some(x=>x!==0)",
  'keyboard leaves driver name editable': "['a','s','d','w','ArrowLeft','ArrowRight'].every(k=>!emit('keydown',k,'name')) && !Object.values(keys).some(Boolean)",
  'race space leaves input editable':race+"const orig=race; !emit('keydown',' ','name') && race===orig",
  'keyboard steering in race':race+"emit('keydown','w');const up=keys.up; emit('keyup','w'); !!up && !keys.up",
  'release stuck keys on window blur':race+"emit('keydown','w');emit('blur','');!keys.up",
  'pause preserves the active attempt': train+"const state=JSON.stringify([tr.car,tr.ret,tr.s]); $('bTrain').onclick();loop();$('bTrain').onclick(); mode==='train' && JSON.stringify([tr.car,tr.ret,tr.s])===state",
  'race to training clears race state':race+"$('bTrain').onclick(); draw(); updateText(); mode==='train' && !race",
  'new driver clears previous race and stale stats':race+"updateText(); const old=$('board').children.length; $('bNew').onclick(); updateText(); draw(); !drv && !race && !tr && mode==='idle' && (old===2 && $('board').children.length===0) && !$('tiles').innerHTML",
  'race track change starts cars on the new track':race+"$('trackSel').value='twister'; $('trackSel').onchange();track.name==='twister' && (!race||race.cars.every(({car})=>car.steps===0 && car.x===track.cx[0] && car.y===track.cy[0]))",
  'training track change resets the current attempt':train+"$('trackSel').value='twister'; $('trackSel').onchange(); track.name==='twister' && (!tr|| (tr.car.steps===0 && tr.car.x===track.cx[0] && tr.car.y===track.cy[0] && tr.ret===0))",
};
let total=0;
for(const [name,code] of Object.entries(tests)) {
  try {const ok=!!setup()(code); if(ok)total++; console.log(ok?'PASS':'FAIL',name)}
  catch(e){console.log('ERROR',name,e.message)}
}
console.log(total +'/'+Object.keys(tests).length+' passed');
if(total!==Object.keys(tests).length)process.exitCode=1;
