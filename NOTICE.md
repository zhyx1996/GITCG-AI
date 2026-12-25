# 依赖与资料来源

- [Piovium / genius-invokation](https://github.com/piovium/genius-invokation/tree/700df3b5c62a757129e5f4a53ee4364b949576d3) 提供模拟器及卡面定义。附 [上游许可文本](notices/Piovium-LICENSE.txt)。卡面库在运行时从指定版本生成。
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 用于文本特征，仓库不分发权重。
- [召唤之巅](https://github.com/gjfLeo/summoners-summit/tree/37987cd6bf7bb1a3aaef65f1083e5a35f6a261d3/server/data/games) 的公开赛事记录经分享码解码、校验和去重得到 [牌组池](data/arena/decks.jsonl)，保留 [原许可](data/arena/summit-LICENSE.txt)。refs 指向上游赛事记录，不是本次评测编号。
- [BetterGI 脚本仓库](https://github.com/babalae/bettergi-scripts-list/tree/b38524d6c4e8e090f048791e16403e18db0acb90) 的“七圣召唤七日历练全自动/牌组策略”提供 [11 套文本策略](data/bettergi/README.md)及作者注释。上游仓库未声明适用于这批文本的统一许可证，本仓库保留来源、提交和作者信息。
- [GGScanner](https://github.com/Anyrainel/GGScanner/tree/d9a0baaf15ce17b73baf364c8fac2fd7c9411f3b) 提供七圣召唤协议结构及实时采集接线方式。项目中只保留无 GUI 的 GCG 采集链路和协议解码，未包含账号扫描、OCR 或 GUI。
- [auto-artifactarium](https://github.com/konkers/auto-artifactarium/tree/4ba25fac64b88970143af6bc2a2ef51338e620d0) 提供 KCP、握手、解密和 Oodle 解压实现，采用 MIT 许可；本地补丁与来源说明见 `capture-sidecar/notices/`。
- [mhy-kcp](https://github.com/hashblen/mhy-kcp/tree/1acf4ba5) 提供 KCP 传输实现，采用 MIT 许可。
- [米哈游规则书](https://webstatic.mihoyo.com/ys/event/e20221207-card-dhcksn/) 及模拟器规则实现用于核对标准对局，不采用自行巧局规则。
- legacy/model.py 与训练基线沿用早期 transformer-bot 分支的工作。此处未为项目整体另行指定许可证。第三方许可仅对应各自材料。

非官方研究项目，游戏名称和相关商标归各自权利人所有。
