"""Topmost advice viewer. It never claims BetterGI commands or sends game input."""
import os
from queue import SimpleQueue
from threading import Thread
from urllib.request import Request
from .desktop import fetch, local


def summary(data):
    if not data:
        return "未连接", "等待本地建议服务", "", ""
    detail = data.get("detail") or {}
    mode = "NPC 单局" if data.get("execution") else "仅建议"
    if data.get("stopped"):
        return "执行已停止", data.get("message","本局结束"), "", ""
    if data.get("pending"):
        return mode, "等待游戏确认操作", "", ""
    top = detail.get("top") or []
    value = detail.get("value")
    return (mode, top[0] if top else data.get("message","等待快照"),
            "   ".join(f"{i}  {x}" for i,x in enumerate(top[1:3],2)),
            f"胜率估计 {value:.1%}" if value is not None else "")


def main():
    import tkinter as tk
    root = tk.Tk()
    root.title("七圣助手 · 建议")
    root.attributes("-topmost", True)
    root.attributes("-alpha", .96)
    root.configure(bg="#192942")
    root.geometry(f"336x226+{max(0,root.winfo_screenwidth()-370)}+90")
    root.minsize(300,210)
    root.columnconfigure(0,weight=1)
    root.rowconfigure(2,weight=1)

    def label(row,col,color,size,span=1):
        w = tk.Label(root,anchor="w",justify="left",wraplength=306,bg="#192942",
                     fg=color,font=("Microsoft YaHei UI",size))
        w.grid(row=row,column=col,columnspan=span,sticky="ew",padx=12,pady=4)
        return w

    mode = label(0,0,"#9ec8fc",10)
    value = label(0,1,"#c6e6d5",10)
    primary = label(1,0,"#f9db9b",13,2)
    rest = label(2,0,"#d1dded",10,2)
    results = SimpleQueue()
    url = os.getenv("PIOVIUM_DASHBOARD")
    def stop():
        if not url:
            return
        req = Request(url,b"",headers={"Origin":url.rsplit("/",1)[0],"X-Action":"stop"})
        try:
            with local.open(req,timeout=3) as resp:
                import json
                mode.config(text=json.load(resp)["message"])
        except OSError:
            mode.config(text="请在主窗口停止")

    button = tk.Button(root,text="停止本机建议服务",command=stop,bg="#804549",fg="white",relief="flat")
    button.grid(row=3,column=0,columnspan=2,sticky="ew",padx=12,pady=8)
    def read():
        try:
            results.put(summary(fetch("18763/advice")))
        except Exception:
            results.put(summary({}))
    def poll():
        Thread(target=read,daemon=True).start()
        root.after(80,display)
    def display():
        if results.empty():
            root.after(80,display)
            return
        values = results.get()
        for widget,text in zip((mode,primary,rest,value),values):
            widget.configure(text=text)
        button.configure(state="normal" if url and values[0]!="未连接" else "disabled")
        root.after(650,poll)
    poll()
    root.mainloop()


if __name__=="__main__":
    main()
