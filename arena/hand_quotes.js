// Display only. An empty Map is a valid quote for a free card.
const pioviumQuotes = new Map()
// j is Solid's signal factory in the pinned 0.23.0 module.
const [quoteRevision, bumpQuotes] = j(0)
let quoteRound, quoteHand = new Map()
function displayQuote(card) {
  quoteRevision()
  const entry = pioviumQuotes.get(card.id)
  return entry?.definition === card.definitionId ? entry.cost : undefined
}

function attachmentCost(card) {
  const order = [8,1,2,3,4,5,6,7,0]
  const cost = new Map((card.definitionCost ?? []).map(x => [x.type,x.count]))
  let modified = false
  for (const mod of card.attachment ?? []) {
    let amount = mod.variableValue ?? 1
    if (mod.definitionId === 201) {
      const type = order.find(k => cost.has(k)) ?? 8
      cost.set(type, (cost.get(type) ?? 0) + amount)
    } else if (mod.definitionId === 202) {
      for (const type of order) {
        if (!amount) break
        if (!cost.has(type)) continue
        const n = Math.min(amount,cost.get(type))
        cost.set(type,cost.get(type)-n)
        amount -= n
      }
    } else continue
    modified = true
  }
  return modified ? cost : undefined
}

export function updateHandQuotes(state, actions) {
  if (state) {
    if (state.phase !== 3 || state.roundNumber !== quoteRound) pioviumQuotes.clear()
    quoteRound = state.roundNumber
    quoteHand = new Map(state.player[0].handCard.map(c => [c.id,c]))
    for (const id of pioviumQuotes.keys()) if (!quoteHand.has(id)) pioviumQuotes.delete(id)
  } else {
    pioviumQuotes.clear()
    const ambiguous = new Set()
    for (const {action, requiredCost, validity=0} of actions) {
      if (action?.$case !== "playCard" || ![0,3].includes(validity)) continue
      const id = action.value.cardId, card = quoteHand.get(id)
      if (!card || ambiguous.has(id) || (action.value.cardDefinitionId &&
          action.value.cardDefinitionId !== card.definitionId)) continue
      const cost = new Map(requiredCost.map(({type,count}) => [type,count]))
      const old = pioviumQuotes.get(id)?.cost
      if (old && (old.size !== cost.size || [...old].some(([k,v]) => cost.get(k)!==v))) {
        ambiguous.add(id)
        pioviumQuotes.delete(id)
      } else pioviumQuotes.set(id,{definition:card.definitionId, cost, quoted:true})
    }
  }
  for (const [id,card] of quoteHand) {
    const signature = JSON.stringify([card.definitionId,card.definitionCost,card.attachment])
    const old = pioviumQuotes.get(id)
    if (old?.quoted && (!state || old.signature === signature)) {
      old.signature = signature
      continue
    }
    const cost = attachmentCost(card)
    if (cost) pioviumQuotes.set(id,{definition:card.definitionId,cost})
    else pioviumQuotes.delete(id)
  }
  bumpQuotes(x => x+1)
  return [...pioviumQuotes.values()].some(x=>x.quoted)
}
