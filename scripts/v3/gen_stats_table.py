import json
import os

P = r"E:\wce\v3_out\stats_report.json"
d = json.load(open(P, encoding="utf-8"))
order = ["H_v2_active_vs_S", "H_v2_active-nomask_vs_S", "H_v2_vs_S", "HSV_vs_S",
         "CalibManifold_Aug_vs_S", "H_vs_S", "L_vs_S", "X_vs_S", "E_vs_S", "O_vs_S"]

cn = ["| 对比 | ΔAP50 (test) | 95% CI | p | Holm | IUT p (val∩test) | IUT Holm |",
      "|---|---:|---|---:|---:|---:|---:|"]
en = ["| Contrast | ΔAP50 (test) | 95% CI | p | Holm | IUT p (val∩test) | IUT Holm |",
      "|---|---:|---|---:|---:|---:|---:|"]
for k in order:
    r = d.get(k, {})
    t = r.get("test")
    if not t:
        continue
    name = k.replace("_vs_", " vs ")
    delta = f"{t['delta_mean']:+.4f}"
    ci = f"[{t['ci_lo']:+.4f}, {t['ci_hi']:+.4f}]"
    p = f"{t['p_two_sided']:.3f}"
    h = f"{r.get('holm_test', float('nan')):.3f}"
    iut = r.get("iut_p")
    iuth = r.get("iut_holm")
    iuts = f"{iut:.3f}" if iut is not None else "—"
    iuths = f"{iuth:.3f}" if iuth is not None else "—"
    cn.append(f"| {name} | {delta} | {ci} | {p} | {h} | {iuts} | {iuths} |")
    en.append(f"| {name} | {delta} | {ci} | {p} | {h} | {iuts} | {iuths} |")

cn.append("")
cn.append("注：bootstrap 单位=成像簇（1,000 次重采样）；ΔAP50 = 前者 − S；CI 为百分位区间；"
          "IUT 以 val 与 test 为共主终点（p_IUT = max(p_val, p_test)），再作 Holm。")
en.append("")
en.append("Note: bootstrap unit = imaging cluster (1,000 resamples); ΔAP50 = method − S; "
          "CI = percentile interval; IUT uses val and test as co-primary endpoints "
          "(p_IUT = max(p_val, p_test)), then Holm.")

open(r"E:\wce\v3_out\stats_table_cn.md", "w", encoding="utf-8").write("\n".join(cn))
open(r"E:\wce\v3_out\stats_table_en.md", "w", encoding="utf-8").write("\n".join(en))
print("\n".join(cn))
