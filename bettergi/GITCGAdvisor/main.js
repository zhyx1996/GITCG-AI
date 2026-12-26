(async function () {
    let previous = "";
    while (true) {
        const reply = await http.request("GET", "http://127.0.0.1:18763/advice");
        if (reply.status_code !== 200) throw new Error("本地建议服务不可用");
        const {message} = JSON.parse(reply.body);
        if (message !== previous) log.info(message);
        previous = message;
        await sleep(500);
    }
})();
