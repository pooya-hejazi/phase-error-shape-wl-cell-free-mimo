"""Populate manuscript cells directly from the two campaigns."""
from episode import rows
from dispatch10 import ROOT
from evaluate10 import ARMS

P=ROOT.parent/"paper"
LABEL={"fixed":"Fixed","blind":"Constant estimates","all":"Always try","open":"Relaxed",
       "reserve":"Proposed selector","run":"Without early stop","select":"Conservative",
       "monitor":"Monitor only","cpu_only":"CPU only","delay_only":"Delay only","uniform":"Uniform",
       "quick32":"32 maps, relaxed","prio_bank":"Stationary","prio_full":"Dense history",
       "prio_strength":"Dense, variable blend","prio_path":"Dense, fixed blend",
       "prio_clock_only":"Clock on alert","prio_clock_gate":"Clock on vote",
       "shared_reserve":"Shared queue","shared_select":"Shared conservative",
       "shared_blind":"Shared constant","shared_open":"Shared relaxed"}
for n in (4,8,16,32):LABEL["prio_c"+str(n)]=f"{n} maps"
for name in ARMS:
    if name.startswith("park_"):LABEL[name]="Stop, "+LABEL[name[5:]].lower()

def tab(tag,caption,header,body):
    count=1+header.count("&")
    assert all(len(entry)==count for entry in body)
    tex=[r"\begin{table}[!tb]",r"\centering",r"\caption{"+caption+r"}\label{tab:"+tag+"}",
         r"\footnotesize",r"\setlength{\tabcolsep}{3.0pt}",r"\begin{tabular}{@{}l"+"r"*(count-1)+r"@{}}",
         r"\toprule",header+r"\\",r"\midrule"]
    tex.extend(" & ".join(entry)+r"\\" for entry in body)
    tex+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    return "\n".join(tex)+"\n"


def interval(file,suffix,caption):
    body=[]
    for r in rows(file+".csv"):
        name=LABEL[r["control"]]
        exp=r.get("metric")=="expired"
        digits=3 if exp else 6
        if exp:name="Expired count"
        body.append([name,*[f'{float(r[k]):.{digits}f}' for k in ("delta","low","high")],r["positive"]])
    return tab("ci"+suffix,caption,"Reference & Mean & Lower & Upper & Positive",body)


def tables():
    a=rows("means10.csv")
    b=rows("fresh_means10.csv")
    old={r["rule"]:r for r in a if r["case"]=="mixed" and r["quiet"]=="0"}
    new={r["rule"]:r for r in b if r["case"]=="isolated"}
    def fmt(m,k,n=5):return f"{float(m[k]):.{n}f}"
    selected=["fixed","monitor","prio_bank","prio_c8","select","blind","all","open","cpu_only","reserve","run"]
    main=[[LABEL[m],fmt(old[m],"net"),fmt(old[m],"expired",2),fmt(new[m],"net"),fmt(new[m],"expired",2)]
          for m in selected]
    yield "net10",tab("net10",r"Mean net sum score (bit/s/Hz) and expired revisions per stream. A uses one shared queue on 48 layouts. B stages summaries separately on 32 new layouts. Compare rows within each experiment.",
                    "Receiver & Net A & Exp. A & Net B & Exp. B",main)
    body=[[LABEL[m],fmt(old[m],"net"),fmt(new[m],"net"),fmt(new[m],"sent",2),fmt(new[m],"timely",2)]
          for m in sorted(ARMS,key=lambda m:-float(new[m]["net"]))]
    yield "all10",tab("all10",r"All rules on shared staging (A) and separate staging (B). The last two columns give mean launches and timely revisions per stream in B. Stop applies the same preparation cutoff to a previous rule.",
                   "Receiver & Net A & Net B & Sent B & Timely B",body)
    yield "intervals10",interval("paired10","10a",r"Proposed minus control, shared queue. Adjusted intervals for six net contrasts in bit/s/Hz and one count of expired revisions relative to constant estimates. Positive counts streams with a positive difference.")+interval("fresh_paired10","10b",r"Separate staging on 32 fresh layouts. Proposed minus control in bit/s/Hz with family-adjusted limits. Shared queue uses the same selector and same layouts.")
    names=["Changing","Local only","Idle dispatch","No dispatch","Joint limits","Fast changes",
           "0.5 Gbit/s","Long delay","Full CPU","Limited CPU"]
    cases=list(dict.fromkeys(r["case"] for r in a))
    body=[]
    for name,case in zip(names,cases):
        lookup={r["rule"]:r for r in a if r["case"]==case and r["quiet"]=="0"}
        body.append(["A, "+name]+[fmt(lookup[m],"net",4) for m in ("fixed","reserve","select","blind")])
    for name,case in zip(("Changing","Local only","Partial","0.5 Gbit/s"),("isolated","local","partial","slow")):
        lookup={r["rule"]:r for r in b if r["case"]==case}
        body.append(["B, "+name]+[fmt(lookup[m],"net",4) for m in ("fixed","reserve","select","blind")])
    yield "stress10",tab("stress10",r"Resource sensitivities on changed layouts. Mean net sum score in bit/s/Hz. Constant refers to resource estimates.",
                      "Case & Fixed & Proposed & Conserv. & Constant",body)


if __name__=="__main__":
    for name,content in tables():(P/(name+".tex")).write_text(content,encoding="utf-8")
