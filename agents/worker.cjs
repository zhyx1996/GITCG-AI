// Execute only reviewed, digest-pinned strategy modules. Never load the game UI.
const fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto');
function read(file,hash){
 const data=fs.readFileSync(process.argv[2]+'/'+file);
 if(crypto.createHash('sha256').update(data).digest('hex')!==hash)throw Error(file+' checksum');
 return data.toString('utf8');
}
const mode=process.argv[3], deck=process.argv[4], ctx=vm.createContext({}, {codeGeneration:{strings:false,wasm:false}});
function run(s){return vm.runInContext(s,ctx,{timeout:3000})}
if(mode==='expert'){
 const src=read('deck.js','80900be5370174282851490aabc896cc146528e7e44cf0ea4e572035673a23e9');
 const block=src.split('// @module common-host')[0].split('case "'+deck+'": {')[1].split(/\n;break;/)[0];
 run(block);
 run('var T=globalThis.TCG, memory=T.freshMemory({newGame:true}), prev=null, last=null;');
}else{
 const lines=read('dst.js','bb9dd1624be13f8123db1bb23fab584b71227a0c66f9a6c2b586f77ca340b942').split('\n');
 const code=[[171,322],[361,399],[949,954],[1605,1667],[1746,1984],[4009,4125]]
   .map(([i,j])=>lines.slice(i-1,j).join('\n')).join('\n');
 run(code);
 ctx.weights=read('policy.json','4fcdf3f865672eab4cbb7a6cb3966406c1b4411fe15033c416b957cf68bb99dd');
 run('const CFG={useModel:true},strategy={model:new PolicyModel(JSON.parse(weights))},debugLog=()=>{},log={error(s){throw Error(s)}}');
}
function expert(s){
 if(s.opening){
  const hand=s.opening.map((name,i)=>T.observedCard(name,i));
  return T.openingPlan(hand,hand.map(()=>false),{enemyCount:3});
 }
 if(s.reroll)return T.rerollPlan(s.reroll.map(element=>({element})),memory,{enemyCount:3});
 last=s.accepted?globalThis.proposed:null;
 s.hand=s.hand.map((h,i)=>({...T.observedCard(h.name,i),currentCost:h.cost,attachments:h.attachments}));
 if(prev&&last&&T.commit)T.commit(memory,last,prev,{...s,confirmed:true});
 if(prev&&prev.round!==s.round&&T.nextRound)T.nextRound(memory);
 if(T.noteBoard)T.noteBoard(memory,s);
 let a=T.choose(s,memory);
 if(a.type==='probe' && a.skill && T.recordSkillCost) {
   T.recordSkillCost(s,memory,a,s.quotes[a.skill]??null,'piovium');
   a=T.choose(s,memory);
 }
 prev=s;last=null;
 const card=s.hand.find(h=>h.id===a.id);
 return {type:a.type,id:a.id,skill:a.skill,target:a.target,who:a.who,index:a.index,
    hand:card?.index,reason:String(a.reason||a.type).slice(0,150),raw:a};
}
run(expert.toString());
const rl=require('node:readline').createInterface({input:process.stdin});
rl.on('line',line=>{
 try{
  ctx.wire=line;
  const out=run(mode==='expert'?'expert(JSON.parse(wire))':'chooseAction(...JSON.parse(wire))');
  console.log(JSON.stringify(out));
  if(mode==='expert' && out.raw)ctx.proposed=out.raw;
 }catch(e){console.log(JSON.stringify({error:String(e),at:String(e.stack).split('\n').slice(0,5)}))}
});
