import './compat.mjs'
import {Game,createRpcResponse} from '@gi-tcg/core'
import getData from '@gi-tcg/data'
import fs from 'node:fs'
const arg=process.argv.find(x=>x.startsWith('--decks='));
const d=arg?JSON.parse(fs.readFileSync(arg.slice(8),'utf8')):JSON.parse(fs.readFileSync(new URL('../../agents/decks.json',import.meta.url)))
const data=getData("v7.3.0")
// Redact BEFORE emitting a fixture. Native RPC actions are a separate answer key.
const face=[0,1,2,3,4,7,5,6,8];
const names=Object.keys(d);
const count=Number(process.argv[2]??22);
const option=(key,fallback)=>{const x=process.argv.find(x=>x.startsWith('--'+key+'='));return x===undefined?fallback:Number(x.slice(key.length+3))};
const salt=option('shuffle',0),start=option('start',0);
if(!Number.isSafeInteger(count)||count<0||!Number.isSafeInteger(start)||start<0||!Number.isInteger(salt)||!Number.isInteger(option('step',1)))
  throw Error('invalid count, start or shuffle');
if(arg && (!Number.isSafeInteger(start)||names.length%2))throw Error('deck pairing requires an even pool');
if(!arg && start!==0)throw Error('start requires --decks');
if(arg && start+count>names.length)throw Error('run exceeds supplied deck fixtures');
// Seeded permutation: split runs use the same --shuffle value and disjoint --start ranges.
for(let j=names.length-1;j>0;j--){let n=(Math.imul(471100+j*7919+salt,1664525)+1013904223)>>>0;const k=n%(j+1);[names[j],names[k]]=[names[k],names[j]]}
const pool=arg?Object.values(d):names.map(k=>d[k]);
function fixture(state,actions,game,step,deckConfig){
  const viewer=state.currentTurn+1, cards=[], refs=new Map();
  function add(e,seat,ref){
    const guid=cards.length+1, v=e.variables, tokens=[];
    refs.set(e.id,[guid,ref]);
    for(const [k,key] of Object.entries({health:1,maxHealth:2,energy:4,maxEnergy:5,usage:8,duration:6,nightsoul:27,fightingSpirit:28,serpentsSubtlety:30}))
      if(Number.isInteger(v[k]) && v[k]>=0)tokens.push({key,value:v[k]});
    for(const a of v.aura===113?[1,7]:v.aura?[v.aura]:[]) tokens.push({key:8+face[a],value:1});
    cards.push({guid,id:e.definition.id,is_show:true,controller_id:seat,token_list:tokens});
    return guid
  }
  const fields=state.players.map((p,i)=>{
    const seat=i+1,own=seat===viewer,side=own?'self':'opponent';
    function zone(items,k){return {card_list:items.map((e,j)=>add(e,seat,side+'/'+k+'/'+j))}}
    const character_zone=zone(p.characters,'character'), modify_zone_map={};
    for(const c of p.characters){
      const [guid,ref]=refs.get(c.id);
      modify_zone_map[guid]={card_list:c.entities.map((e,j)=>add(e,seat,ref+'/'+e.definition.type+'/'+j))};
    }
    const hand_zone=own?zone(p.hands,"hand_card"):{card_list:p.hands.map((_,j)=>10000+j)};
    if(own) for(const c of p.hands) if(c.attachments.length) modify_zone_map[refs.get(c.id)[0]]=zone(c.attachments,"attachment");
    return {controller_id:seat,character_zone,modify_zone_map,on_stage_character_guid:refs.get(p.activeCharacterId)[0],
      hand_zone,
      assist_zone:zone(p.supports,'support'),summon_zone:zone(p.summons,'summon'),on_stage_zone:zone(p.combatStatuses,'status'),
      dice_count:p.dice.length,dice_side_list:own?p.dice.map(n=>face[n]):[],deck_card_num:p.pile.length,is_passed:p.declaredEnd}
  });
  const quote={is_can_attack:true,skill_costs:[],play_card_cost_list:[],select_on_stage_cost_list:[]};
  const expected=[], checks=[];
  for(const a of actions){
    const m=a.action.$case,v=a.action.value;
    const cost_list=a.requiredCost.filter(x=>x.type!==10&&x.count).map(x=>({key:[10,11,12,13,14,17,15,16,3,1,null,v.skillDefinitionId===11163?20:19][x.type],value:x.count}));
    if(m==='useSkill')quote.skill_costs.push({skill_id:v.skillDefinitionId,cost_list});
    if(m==='playCard'&&!quote.play_card_cost_list.some(c=>c.card_guid===refs.get(v.cardId)[0]))
      quote.play_card_cost_list.push({card_guid:refs.get(v.cardId)[0],card_id:v.cardDefinitionId,cost_list});
    if(m==='switchActive')quote.select_on_stage_cost_list.push({card_guid:refs.get(v.characterId)[0],cost_list});
    if(a.validity!==0)continue;
    const targets=[...(v.targetIds??[])];
    checks.push({fast:a.isFast, dice:a.autoSelectedDice.length, costs:a.requiredCost.map(x=>[x.type,x.count])});
    if(v.mainDamageTargetId!=null&&!targets.includes(v.mainDamageTargetId))targets.push(v.mainDamageTargetId);
    if(m==='switchActive')targets.push(v.characterId);
    expected.push([m,v.skillDefinitionId??refs.get(v.cardId??v.removedCardId)?.[1]??null,targets.map(t=>refs.get(t)[1]),face[v.targetDice]??null]);
  }
  const duel={controller_id:viewer,cur_controller_id:viewer,phase:{phase_type:5},round:state.roundNumber,field_list:fields,card_list:cards};
  return {used_skills:[...state.players[viewer-1].roundSkillLog.values()].flat(),initial:[...deckConfig[viewer-1].cards].sort((a,b)=>a-b),game,step,shard:arg?start:-1,deck:pool.indexOf(deckConfig[viewer-1])+':'+deckConfig[viewer-1].characters.join('/'),duel,expected,checks,quote,legend:[state.players[viewer-1].legendUsed,state.players[2-viewer].legendUsed]}
}
for(let offset=0;offset<count;offset++){
  const game=start+offset;
  let seed=471100+game,step=0;
  // Each tournament pair plays twice with seats exchanged. Full pool gives every deck one game in each seat.
  const deckConfig=arg?[0,1].map(i=>d[names[Math.floor(game/2)*2+(i^(game%2))]]):[0,1].map(i=>d[names[(game+i*11)%names.length]]);
  const pick=xs=>xs[(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%xs.length];
  const decks=[0,1].map(i=>{
    const deck=deckConfig[i],cards=[...deck.cards];
    for(let j=cards.length-1;j>0;j--){const k=pick(cards.map((_,i)=>i).slice(0,j+1));[cards[k],cards[j]]=[cards[j],cards[k]]}
    return {...deck,cards,noShuffle:true}
  });
  const g=new Game(Game.createInitialState({data,versionBehavior:"v7.3.0",decks,randomSeed:471100+game}));
  let pending, previousSwitch=false;
  g.onPause=async()=>{};
  for(const p of g.players)p.io.rpc=async({request:r})=>{
    const m=r.$case,v=r.value;
    if(m!=='action')return createRpcResponse(m,{switchHands:{removedHandIds:[]},rerollDice:{diceToReroll:[]},
      chooseActive:{activeCharacterId:v.candidateIds?.[0]},selectOption:{selectedIndex:0},selectCard:{selectedDefinitionId:v.candidateDefinitionIds?.[0]}}[m]);
    const f=fixture(g.state,v.action,game,step++,deckConfig);
    if(pending) console.log(JSON.stringify(pending));
    pending={...f, previousSwitch, final_step:false};
    const valid=v.action.filter(a=>!a.validity);
    const plays=valid.filter(a=>['playCard','useSkill'].includes(a.action.$case));
    const chosen=pick(plays.length&&pick([1,2,3,4])!==1?plays:valid);
    previousSwitch=chosen.action.$case==="switchActive";
    return createRpcResponse(m,{chosenActionIndex:v.action.indexOf(chosen),usedDice:chosen.autoSelectedDice});
  };
  g.onIoError=e=>{throw e};
  await g.start();
  if(pending) console.log(JSON.stringify({...pending,final_step:true}));
  console.error(game,step,deckConfig.map(x=>x.characters.join("/")).join(" vs "))
}
