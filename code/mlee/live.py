"""Live progress page: writes results/live.html (auto-refreshes every 5 s) and live.json."""
import json, os, time, html


class Live:
    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.out, self.t0, self.cur = out, time.time(), None
        self.d = {}      # dataset -> model -> dict(status, epoch, epochs, history, metrics)
        self.log = []
        self.finished = False
        self._write()

    def stage(self, ds, model):
        self.cur = (ds, model)
        self.d.setdefault(ds, {}).setdefault(model, dict(status="running", epoch=0, epochs=0, hist=[], metrics=None))
        self.d[ds][model]["status"] = "running"
        self._log(f"{ds} / {model}: started"); self._write()

    def epoch(self, ds, model, ep, epochs, tl, ta, vl, va):
        m = self.d.setdefault(ds, {}).setdefault(model, dict(status="running", epoch=0, epochs=0, hist=[], metrics=None))
        m.update(epoch=ep, epochs=epochs); m["hist"].append([ep, round(tl, 4), round(ta, 4), round(vl, 4), round(va, 4)])
        self._log(f"{ds} / {model}: epoch {ep}/{epochs}  loss {tl:.3f}  train acc {ta:.3f}  val acc {va:.3f}")
        self._write()

    def done(self, ds, model, metrics):
        m = self.d.setdefault(ds, {}).setdefault(model, dict(status="done", epoch=0, epochs=0, hist=[], metrics=None))
        for k, v in self.d[ds].items():
            if k.startswith("classical"): v["status"] = "done"; v["epoch"] = v["epochs"] = 1
        m["status"] = "done"; m["metrics"] = {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}
        self._log(f"{ds} / {model}: DONE  acc {metrics.get('accuracy', 0):.3f}  F1 {metrics.get('f1_macro', 0):.3f}")
        self._write()

    def finish(self):
        self.finished = True; self._log("ALL DONE"); self._write()

    def _log(self, s):
        self.log.append(f"{time.strftime('%H:%M:%S')}  {s}"); self.log = self.log[-60:]; print(s, flush=True)

    def _write(self):
        json.dump(dict(d=self.d, log=self.log, finished=self.finished), open(os.path.join(self.out, "live.json"), "w"))
        rows = []
        for ds, ms in self.d.items():
            for mn, m in ms.items():
                pct = 100 if m["status"] == "done" else (100 * m["epoch"] / m["epochs"] if m["epochs"] else 0)
                met = m["metrics"] or {}
                last = m["hist"][-1] if m["hist"] else None
                rows.append(
                    f"<tr><td>{html.escape(ds)}</td><td>{html.escape(mn)}</td>"
                    f"<td><div class=bar><div style='width:{pct:.0f}%'></div></div>{m['epoch']}/{m['epochs'] or '-'}</td>"
                    f"<td>{last[1] if last else ''}</td><td>{last[4] if last else ''}</td>"
                    f"<td>{met.get('accuracy', '')}</td><td>{met.get('recall_macro', '')}</td><td>{met.get('f1_macro', '')}</td>"
                    f"<td>{'✔' if m['status'] == 'done' else '…'}</td></tr>")
        refresh = "" if self.finished else "<meta http-equiv='refresh' content='5'>"
        el = int(time.time() - self.t0)
        page = f"""<!doctype html><meta charset=utf-8>{refresh}<title>MLEE live training</title>
<style>body{{font:14px system-ui;margin:20px;background:#0f1419;color:#e6e6e6}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:5px 9px;border-bottom:1px solid #2a3340;text-align:left}}.bar{{background:#2a3340;width:120px;height:8px;display:inline-block;margin-right:8px;border-radius:4px}}
.bar div{{background:#4ade80;height:8px;border-radius:4px}}pre{{background:#0b0f14;padding:10px;max-height:300px;overflow:auto}}</style>
<h2>MLEE live training {'(finished)' if self.finished else '(running, page refreshes every 5 s)'}</h2>
<p>Elapsed {el // 60} min {el % 60} s</p>
<table><tr><th>Dataset</th><th>Method</th><th>Progress</th><th>Train loss</th><th>Val acc</th><th>Test acc</th><th>Test recall</th><th>Test F1</th><th></th></tr>{''.join(rows)}</table>
<h3>Log</h3><pre>{html.escape(chr(10).join(self.log[::-1]))}</pre>"""
        open(os.path.join(self.out, "live.html"), "w", encoding="utf-8").write(page)
