"""Figures for paired first moves, extraction under a disturbance budget and example shelves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .collect_retrieval import OBJECTS, object_poses, scene
from .environment import Camera
from .goal_swap import ROOT, deserialize
from .retrieval import RetrievalTask


COLORS = {"retrieval":"#166d64", "target_information":"#ac582c", "scene_information":"#6a5995",
          "geometric":"#354d65"}
NAMES = {"retrieval":"Retrieval MPC", "target_information":"Target information",
         "scene_information":"Scene information", "geometric":"Geometric"}


def overview(path, rows, pairs):
    fig, axes = plt.subplots(1, 3, figsize=(15.7,5.6), gridspec_kw={"width_ratios":[1,1.02,1.35]})
    fig.subplots_adjust(left=.062,right=.984,top=.77,bottom=.22,wspace=.45)
    fig.suptitle("What changes when the requested object changes?", x=.035, y=.98, ha="left", fontsize=22)
    fig.text(.036,.87,f"{len(pairs)} paired shelves   ·   Both queries start from identical wrist RGB-D and physical state",
             fontsize=12,color="#45606b")
    kinds = ["grasp","look","push"]
    if any(p[c] == "stop" for p in pairs for c in ("blue_first","orange_first")):
        kinds.append("stop")
    matrix = np.zeros((len(kinds),len(kinds)), int)
    for p in pairs:
        matrix[kinds.index(p["blue_first"]),kinds.index(p["orange_first"])] += 1
    ax = axes[0]
    ax.imshow(matrix,cmap="BuGn", vmin=0, vmax=max(matrix.max(),1))
    for (i,j),n in np.ndenumerate(matrix):
        ax.text(j,i,str(n),ha="center",va="center",fontsize=17,color="white" if n>matrix.max()*.65 else "#253d42")
    ax.set_xticks(range(len(kinds)),kinds); ax.set_yticks(range(len(kinds)),kinds)
    ax.set_ylabel("Blue box requested"); ax.set_xlabel("Orange cube requested")
    ax.set_title("A   First action on the same shelf",loc="left",fontsize=12,pad=12)
    ax = axes[1]
    families = ["contact","separated","aligned","offset"]
    rng = np.random.default_rng(17)
    for i,family in enumerate(families):
        group = [p for p in pairs if p["family"] == family]
        diff = [float(p["orange_other_mm"])-float(p["blue_other_mm"]) for p in group]
        ax.scatter(np.asarray(diff),i+rng.uniform(-.17,.17,len(diff)),s=18,alpha=.6,color="#648d94")
        if diff:
            ax.plot(np.mean(diff),i,"D",c="#172f38",ms=6)
    ax.axvline(0,c="#8998a0",lw=.9); ax.set_yticks(range(4),families)
    ax.set_xscale("symlog",linthresh=25)
    usable_ticks = [x for x in (-1000,-100,0,100,1000,20000) if ax.get_xlim()[0] <= x <= ax.get_xlim()[1]]
    ax.set_xticks(usable_ticks,[f"{x:,}" for x in usable_ticks])
    ax.invert_yaxis(); ax.set_xlabel("Orange-goal minus blue-goal\nnon-goal movement (mm)")
    ax.set_title("B   Paired disturbance difference",loc="left",fontsize=12,pad=12)
    ax = axes[2]
    for method,color in COLORS.items():
        group = [r for r in rows if r["method"] == method]
        values = np.sort([r["other_mm"] for r in group if r["success"]])
        end = max(400., max((r["other_mm"] for r in rows if r["method"] in COLORS), default=0.))
        ax.step(np.r_[0,values,end],np.r_[0,np.arange(1,len(values)+1),len(values)]/len(group),
                where="post",color=color,label=NAMES[method],lw=1.8)
    ax.axvline(115,c="#56616a",ls=":",lw=1.3)
    ax.set_xscale("symlog",linthresh=50)
    ticks = [x for x in (0,50,115,500,2000,20000) if x < end]
    ax.set_xticks(ticks,[f"{x:,}" for x in ticks])
    ax.set_ylim(0,1.04); ax.set_xlim(-5,end*1.15)
    ax.set_xlabel("Allowed non-goal movement (mm)"); ax.set_ylabel("Fraction of all requests")
    ax.set_title("C   Correct extraction within limit",loc="left",fontsize=12,pad=12)
    ax.legend(loc="lower right",fontsize=9,frameon=False)
    for ax in axes[1:]:
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.04,.055,"Each dot is a shelf and each diamond is a family mean. All requests count toward the success curves. The dotted line marks 115 mm.",fontsize=10,color="#45606b")
    fig.savefig(path/"paired_outcomes.png",dpi=155)
    plt.close(fig)


def examples(path, rows, pairs):
    by_pair = {}
    for pair in pairs:
        key = (pair["blue_first"], pair["orange_first"])
        by_pair.setdefault(key, pair)
    selected = sorted(by_pair.values(), key=lambda p:int(p["seed"]))[:4]
    fig, axes = plt.subplots(len(selected), 4, squeeze=False, figsize=(14,1.72*len(selected)+1.4),
                             gridspec_kw={"width_ratios":[1.05,1.5,1.5,1.25]})
    fig.subplots_adjust(left=.03,right=.99,top=1-.85/fig.get_figheight(),bottom=.06,hspace=.17,wspace=.12)
    fig.suptitle("One shelf, two requests",x=.03,y=.992,ha="left",fontsize=21)
    headers = ["Initial wrist view","Request the blue box","Request the orange cube","First command swapped"]
    for ax,h in zip(axes[0],headers):
        ax.set_title(h,fontsize=11,loc="left")
    for panels,p in zip(axes,selected):
        seed = int(p["seed"])
        family,sizes,xy = scene(seed)
        obs = RetrievalTask(half_sizes=sizes).reset(seed=seed,layout_xy=xy)
        panels[0].imshow(obs.rgb,interpolation="nearest")
        panels[0].text(.015,.02,f"{family}  ·  {seed}",transform=panels[0].transAxes,fontsize=9,
                       bbox=dict(facecolor="white",edgecolor="none",alpha=.87,pad=2))
        for ax in panels:
            ax.axis("off")
        for i,(goal,name) in enumerate(zip(OBJECTS,("cube","box"))):
            r = next(r for r in rows if (r["seed"],r["goal"],r["method"]) == (seed,goal,"retrieval"))
            first = r["first"]
            command = first["kind"].capitalize()
            if command == "Look":
                command += " "+first["params"]["station"]
            if command == "Push":
                command += " left" if first["params"]["end"][0] < first["params"]["start"][0] else " right"
            panels[i+1].text(.02,.73,command,fontsize=15,color=("#2b6484","#aa562b")[i])
            status = "Retrieved" if r["success"] else r["status"].replace("_"," ")
            count = len(r["steps"])
            unit = "action" if count == 1 else "actions"
            panels[i+1].text(.02,.25,f"{status} in {count} {unit}\nOther ({name}) moved {r['other_mm']:.1f} mm",fontsize=11)
            cf = next(r for r in rows if (r["seed"],r["goal"],r["method"]) == (seed,goal,"opposite_command"))
            result = "retrieved" if cf["success"] else cf["status"].replace("_"," ")
            panels[3].text(.02,.72-.45*i,("Blue" if i==0 else "Orange")+f": {result}\nOther moved {cf['other_mm']:.1f} mm",fontsize=10)
    fig.savefig(path/"paired_examples.png",dpi=155)
    plt.close(fig)


def replay(path, rows, pairs):
    """Replay the first grasp/push pair on a common simulation clock."""
    p = next((p for p in pairs if p["blue_first"]=="grasp" and p["orange_first"]=="push"), pairs[0])
    seed = int(p["seed"])
    _,sizes,xy = scene(seed)
    camera = Camera((.35,-.72,.60))
    timelines = []
    for goal in OBJECTS:
        trial = next(r for r in rows if (r["seed"],r["method"],r["goal"])==(seed,"retrieval",goal))
        frames, motion = [], np.zeros(2)
        label = "Initial shelf"
        def capture(model, data):
            rgb,_ = camera.observe(model,data)
            frames.append((float(data.time), Image.fromarray(rgb).resize((320,240),Image.Resampling.NEAREST),
                           label, motion[1-OBJECTS.index(goal)]))
        task = RetrievalTask(half_sizes=sizes,frame_callback=capture)
        task.reset(seed=seed,goal=goal,layout_xy=xy)
        capture(task.model,task.data)
        for j,step in enumerate(trial["steps"],1):
            label = f"Action {j}  /  {step['kind'].capitalize()}"
            before = object_poses(task)[:,:3]
            _,_,_,info = task.step(deserialize(step))
            motion += 1000*np.linalg.norm(object_poses(task)[:,:3]-before,axis=1)
            assert info["status"]==step["status"]
            label = info["status"].replace("_"," ").capitalize()
            capture(task.model,task.data)
        np.testing.assert_allclose(motion,trial["travel_mm"])
        timelines.append(frames)
    times = [np.array([f[0] for f in pane]) for pane in timelines]
    start, end = times[0][0], max(t[-1] for t in times)
    font = ImageFont.load_default(size=16)
    small = ImageFont.load_default(size=13)
    film = []
    for t in np.arange(start,end+1,.125):
        im = Image.new("RGB",(648,327),"#f8faf8")
        draw = ImageDraw.Draw(im)
        draw.text((8,5),f"Shelf {seed}   /   {min(t-start,end-start):.1f} simulated seconds",font=small,fill="#46575f")
        for i,(pane,ts) in enumerate(zip(timelines,times)):
            _,frame,action,dist = pane[max(0,ts.searchsorted(t,side="right")-1)]
            x = 4+322*i
            draw.text((x+4,24),("Request blue box","Request orange cube")[i],font=font,fill=("#285980","#9e5427")[i])
            im.paste(frame,(x,48))
            draw.text((x+4,291),action,font=small,fill="#172b34")
            draw.text((x+4,309),f"Other object after completed actions: {dist:.1f} mm",font=small,fill="#46575f")
        film.append(im)
    film[0].save(path/"same_shelf.gif",save_all=True,append_images=film[1:],duration=100,loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/goal_swap_v1")
    path = parser.parse_args().directory
    rows = [json.loads(line) for line in (path/"trials.jsonl").read_text().splitlines()]
    with (path/"pairs.csv").open(encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    overview(path,rows,pairs)
    examples(path,rows,pairs)
    replay(path,rows,pairs)
