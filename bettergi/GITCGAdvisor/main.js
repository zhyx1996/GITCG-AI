// BetterGI, Chinese UI, 1920x1080 logical coordinates. One game, no blind retries.
(async function () {
    const url = "http://127.0.0.1:18763/advice";
    const used = new Set();
    const fail = text => { throw new Error(text); };
    const check = (condition, text) => { if (!condition) fail(text); };
    const integer = (v,n) => Number.isInteger(v) && v >= 0 && v < n;

    async function api(id) {
        const res = id ? await http.request("POST", url, id, {"Content-Type":"text/plain"})
                       : await http.request("GET", url);
        check(Number(res.status_code) === 200, "本地建议服务不可用");
        return JSON.parse(res.body);
    }

    function find(region, pattern) {
        const frame = captureGameRegion();
        try {
            const list = frame.FindMulti(RecognitionObject.Ocr(...region));
            for (let i=0; i<list.count; i++) {
                const item=list[i];
                if (pattern.test(String(item.text).replace(/\s/g,"")))
                    return [Math.round(item.x+item.width/2),Math.round(item.y+item.height/2)];
            }
        } finally { frame.dispose(); }
        return null;
    }

    function target(t) {
        const own = t.side === "self";
        check(own || t.side==="opponent","未知阵营");
        const i=t.slot;
        if (t.kind==="character" && integer(i,3)) return [[750,960,1175][i],own?720:330];
        check((t.kind==="support" || t.kind==="summon") && integer(i,4),"未知目标");
        const left = (t.kind==="support")===own;
        return [(left?345:1455)+120*(i%2),(own?635:220)+145*Math.floor(i/2)];
    }

    function hand(c) {
        check(integer(c.count-1,10) && integer(c.slot,c.count),"手牌位置无效");
        const gap = Math.min(203, 970 / Math.max(1,c.count-1));
        return [Math.round(1118 + (c.slot-(c.count-1)/2)*gap),1030];
    }

    async function drag(from,to) {
        const events = [{type:4,time:0,mouseX:from[0],mouseY:from[1],mouseButton:"Left"}];
        for (let n=1;n<=16;n++) {
            const xy=from.map((x,i)=>Math.round(x+(to[i]-x)*n/16));
            events.push({type:2,time:240+n*35,mouseX:xy[0],mouseY:xy[1]});
        }
        events.push({type:5,time:1100,mouseX:to[0],mouseY:to[1],mouseButton:"Left"});
        await keyMouseScript.run(JSON.stringify({macroEvents:events,
            info:{name:"GITCG",description:"",x:0,y:0,width:1920,height:1080,recordDpi:1.25}}));
    }

    async function execute(c) {
        // Recheck acknowledgement before any further clicks, including confirmations.
        async function pending() {
            const state=await api();
            if (state.stopped || state.confirmed===c.id) return false;
            check(state.pending===c.id,"动作已失效");
            return state.seq===c.seq;
        }
        async function tap(pt,ms) {
            if (!await pending()) return false;
            click(pt[0],pt[1]);
            await sleep(ms);
            return true;
        }
        if (c.verb==="mulligan" || c.verb==="roll") {
            const roll=c.verb==="roll";
            for (const i of c.slots) {
                check(integer(i,roll?8:5),"选择位置无效");
                if (!await tap(roll?[650+205*(i%4),410+210*Math.floor(i/4)]:[440+260*i,535],250)) return;
            }
            const button=find([680,820,560,250],/^(确定|确认|重投|确认重投|确认替换)$/);
            check(button,"未识别到准备阶段确认键");
            await tap(button,850);
        } else if (c.verb==="choice") {
            const bloom=find([200,150,1520,700],/绽放祝佑.*蔓生|^蔓生$/);
            check(bloom,"未识别到蔓生，请手动选择");
            if (!await tap(bloom,500)) return;
            const confirm=find([600,820,720,250],/^(确定|确认|选择)$/);
            if (confirm) await tap(confirm,700);
        } else if (["choose_active","forced_switch","switch"].includes(c.verb)) {
            if (!await tap(target({kind:"character",side:"self",slot:c.slot}),650)) return;
            await tap([1824,958],900);
        } else if (c.verb==="use_skill") {
            check(integer(c.button,4),"技能位置无效");
            const xy=[1500+108*c.button,957];
            if (!await tap(xy,1200)) return;
            await tap(xy,650);
        } else if (c.verb==="end_round") {
            if (!await tap([79,539],750)) return;
            await tap([79,539],750);
        } else if (c.verb==="play_card" || c.verb==="tune") {
            const from=hand(c), targets=c.targets.map(target), tune=c.verb==="tune";
            if (!await tap([960,1030],650) || !await tap(from,500)) return;
            if (!await pending()) return;
            await drag(from,tune?[1870,540]:[960,505]);
            await sleep(750);
            if (!await pending()) return;
            if (tune) {
                const confirm=find([300,700,1320,380],/^(元素调和|调和|确认调和)$/);
                check(confirm,"未识别到调和确认键");
                await tap(confirm,800);
            } else {
                for (const xy of targets) if (!await tap(xy,650)) return;
                if (!await pending()) return;
                const confirm=find([400,820,1120,250],/^(确定|确认|确认使用)$/);
                if (confirm) await tap(confirm,650);
            }
        } else fail("不支持的动作");
    }

    let previous="", candidate="", since=0;
    while (true) {
        const state=await api();
        if (state.message!==previous) log.info(state.message);
        previous=state.message;
        if (state.stopped) {log.info("本局已结束或数据中断，执行停止");return;}
        check(!state.pending,"上次操作尚未确认，请手动检查");
        const c=state.command;
        if (!c || candidate!==c.id) {
            candidate=c?c.id:"";
            since=Date.now();
        } else if (Date.now()-since>=1800) {
            check(/^[0-9a-f]{32}$/.test(c.id) && !used.has(c.id),"重复或无效指令");
            if ((await api(c.id)).ok) {
                used.add(c.id);
                log.info("执行第"+c.round+"回合 #"+c.seq+" "+c.verb);
                await execute(c);
                const deadline=Date.now()+15000;
                while (true) {
                    const ack=await api();
                    if (ack.stopped) return;
                    if (ack.confirmed===c.id) break;
                    check(Date.now()<deadline && ack.pending===c.id,"操作未确认，停止执行，禁止自动重试");
                    await sleep(350);
                }
                await sleep(900);
            }
        }
        await sleep(500);
    }
})();
