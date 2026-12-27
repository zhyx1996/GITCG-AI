// Display only. An empty Map is a valid quote for a free card.
const pioviumQuotes = new Map()
let quoteRound, quoteHand = new Map()
export function updateHandQuotes(state, actions) {
  if (state) {
    if (state.phase !== 3 || state.roundNumber !== quoteRound) pioviumQuotes.clear()
    quoteRound = state.roundNumber
    quoteHand = new Map(state.player[0].handCard.map(c => [c.id, c.definitionId]))
    for (const [id, quote] of pioviumQuotes) {
      if (quoteHand.get(id) !== quote.definition) pioviumQuotes.delete(id)
    }
  } else {
    pioviumQuotes.clear()
    for (const {action, requiredCost} of actions) {
      if (action?.$case !== "playCard") continue
      const id = action.value.cardId
      if (quoteHand.has(id)) pioviumQuotes.set(id, {
        definition: quoteHand.get(id),
        cost: new Map(requiredCost.map(({type,count}) => [type,count]))
      })
    }
  }
  return pioviumQuotes.size > 0
}
