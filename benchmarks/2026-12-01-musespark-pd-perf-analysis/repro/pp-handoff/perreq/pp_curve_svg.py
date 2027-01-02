"""Draw cost and program breakdown from pp_portfolio.py output. No external assets."""
import argparse

import html
from pathlib import Path

from pp_portfolio import BASE, TPU, VR, interpolate, load


def draw(base, out):
    front = load(base,"PP8_FRONT_JAN02.csv")
    costs = load(base,"PP8_COSTS_JAN02.csv")
    hours = load(base,"PP8_HOURS_JAN02.csv")
    vr = sorted((float(i["p90"]),float(i["tokens_per_gpu"])) for i in load(base,"VR200_DEC19.csv"))
    ink, grey, rule = "#102444", "#465a76", "#dce5ed"
    colors = {"West8":"#246ab8","Exos":"#058275","VR200":"#b64b23"}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="760" viewBox="0 0 1120 760">',
             '<title>Muse AgentX PP8 • TPU7x P/D vs VR200</title>',
             '<rect width="1120" height="760" fill="#fff"/>',
             '<g font-family="Arial, sans-serif">']
    def label(x,y,t,size=16,color=ink,anchor="start",weight=400):
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(t))}</text>')
    def rect(x,y,w,h,color):
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" fill="{color}"/>')
    def dot(x,y,r,c,title=""):
        lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="white" stroke-width="1"><title>{html.escape(title)}</title></circle>')
    X=lambda p: 86+(p-240)*5.65
    Y=lambda t: 423-(t-65)*3.55
    label(40,44,"Muse Spark  /  PP8 prefill + TP8 decode",28,weight=700)
    label(40,77,"Million total tokens per USD  ·  active chips",18,grey)
    for k,x in [("Exos",546),("West8",660),("VR200",792)]:
        dot(x,70,6,colors[k])
        label(x+13,76,k if k!="VR200" else "VR200  /  linear reference",16,colors[k],weight=700)
    for v in (70,90,110,130,150):
        rect(86,Y(v),960,1,rule)
        label(70,Y(v)+6,v,15,grey,"end")
    for p in [250,275,300,325,350,375,400]:
        label(X(p),446,p,15,grey,"middle")
    for j in hours:
        p=float(j['p90'])
        if 240<=p<=410:
            dot(X(p),Y(float(j["total"])*.0036/TPU),4.3,"#b6c4d6",j["job"])
    path=" ".join(f'{X(p):.1f},{Y(interpolate(vr,p)*.0036/VR):.1f}' for p in [240,vr[2][0],410])
    lines.append(f'<polyline points="{path}" fill="none" stroke="{colors["VR200"]}" stroke-dasharray="8 5" stroke-width="2.8"/>')
    dot(X(vr[2][0]),Y(vr[2][1]*.0036/VR),6.5,colors["VR200"])
    label(X(271)+10,Y(vr[2][1]*.0036/VR)-11,"271.0 measured",15,colors["VR200"])
    for j in front:
        p=float(j["p90"])
        if not 240<=p<=410:
            continue
        x,y=X(p),Y(float(j["active_million_per_usd"]))
        c=colors[j["cluster"]]
        dot(x,y,6,c,j["name"]+' · '+j["job"])
        if j["name"] in ("ex31-ppmu84-1","ex31-ppnc70-1","ex30-j4on62-1"):
            label(x+11,y-7,("MU84" if p<310 else "NC70" if p<360 else "CC62")+"  "+format(float(j["active_million_per_usd"]),".2f"),16,c,weight=700)
    label(566,474,"P90 interactivity  ·  tokens/s/user",16,grey,"middle")
    label(40,519,"Chip time per total token",22,weight=700)
    palette=[("#246ab8","P forward"),("#91b7dc","P other"),("#058275","D target"),("#5eb2a1","D other"),("#e3e9f0","Outside programs")]
    for (c,k),x in zip(palette,[390,533,655,784,906]):
        rect(x,506,13,13,c)
        label(x+19,519,k,14,grey)
    for j,y in zip(costs[:2],[546,604]):
        f=lambda key: float(j["total_"+key+"_us"])
        name=j['name'][7:11].upper()
        total=float(j["total_us"])
        label(40,y+26,name,17,ink,weight=700)
        x=125
        for idx,(v,(c,k)) in enumerate(zip([f("P_forward"),f("P_other"),f("D_target"),f("D_draft")+f("D_helper")+f("D_other"),f("P_empty")+f("D_empty")],palette)):
            w=v*26.8
            rect(x,y,w-.6,39,c)
            label(x+w/2,y+25,round(v,1),14,"white" if idx in (0,2) else ink,"middle",700)
            x+=w
        label(x+11,y+26,f"{total:.2f} μs",16,ink,weight=700)
    label(40,691,"Colored dots mark non-dominated hours within each cluster. Grey dots are other PP8 hours. TPU7x $1.03/h, VR200 $3.61/h.",15,grey)
    label(40,718,"MU84 and NC70 use 12 of 12 chips. A West8 12-of-16 allocation costs 33% more per token if all 16 chips are billed.",15,grey)
    lines.append("</g></svg>")
    out.write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    draw(a.base,a.out)
