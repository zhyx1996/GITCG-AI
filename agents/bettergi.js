// Host-neutral adapter. The host supplies observation, transport and UI handles.
// requestId must change whenever a new board or candidate list is observed.
function createDecisionBridge(send) {
  let current = null;
  return {
    invalidate() { current = null; },
    async choose(requestId, row, handles) {
      if (!requestId || !handles.length || row.legal_actions.length !== handles.length)
        throw new Error("missing candidates");
      const token = {};
      current = token;
      const order = handles.slice();
      const msg = {schema:"gitcg-visible-v1", request_id:requestId,
        row:{phase:row.phase,global:row.global,entities:row.entities,legal_actions:row.legal_actions,
             resources:row.resources || [],history:row.history || [],
             public_history:row.public_history ?? null,history_partial:!!row.history_partial}};
      const reply = JSON.parse(await send(JSON.stringify(msg)));
      if (current !== token || reply.schema !== msg.schema || reply.request_id !== requestId ||
          !Number.isInteger(reply.action) || reply.action < 0 || reply.action >= order.length)
        throw new Error("stale or invalid decision");
      current = null;
      return {handle:order[reply.action], index:reply.action, trained:reply.trained};
    }
  };
}
if (typeof module !== "undefined") module.exports = createDecisionBridge;
