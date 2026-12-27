"""Typeset the architecture and an instrumented forward pass as print-ready figures."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from .trace_visual_world import OUTPUT, trace


INK, GREY = "#17232d", "#5c6b74"
BLUE, GREEN, GOLD, PURPLE = "#266591", "#226f60", "#9b4b20", "#665495"
PALE, ICE = "#e9f2ee", "#eaf1f6"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "axes.unicode_minus": False})


class Plate:
    def __init__(self, title, subtitle, height=104):
        self.h = height
        self.fig = plt.figure(figsize=(16.8, height/10), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, 168), ylim=(height, 0))
        self.ax.set_axis_off()
        self.text(4, 2, title, 21, bold=True)
        self.text(4, 7.2, subtitle, 12, GREY)
        self.line(4, 12, 164, 12)

    def text(self, x, y, s, size=12, color=INK, bold=False, align="left"):
        self.ax.text(x, y, s, fontsize=size, color=color, ha=align, va="top",
                     fontweight="bold" if bold else "normal", linespacing=1.3)

    def line(self, x, y, xx, yy, color="#bcc8cd", dashed=False):
        self.ax.plot([x, xx], [y, yy], color=color, lw=1, ls="--" if dashed else "-")

    def arrow(self, x, y, xx, yy, color=INK, dashed=False, bend=0):
        self.ax.annotate("", (xx, yy), (x, y), arrowprops=dict(
            arrowstyle="-|>", lw=1.35, mutation_scale=12, color=color, ls="--" if dashed else "-",
            connectionstyle=f"arc3,rad={bend}", shrinkA=1, shrinkB=1))

    def module(self, x, y, w, h, text, fill=PALE, color=GREEN, size=12):
        self.ax.add_patch(Polygon([(x,y), (x+w-1.2,y), (x+w,y+h/2), (x+w-1.2,y+h),
                                   (x,y+h)], facecolor=fill, edgecolor=color, lw=1))
        self.ax.text(x+w/2-.4, y+h/2, text, fontsize=size, color=color, ha="center", va="center")

    def inset(self, x, y, w, h):
        return self.fig.add_axes([x/168, 1-(y+h)/self.h, w/168, h/self.h])

    def image(self, x, y, w, h, a, **kw):
        ax = self.inset(x,y,w,h)
        ax.imshow(a, interpolation="nearest", **kw)
        ax.set_axis_off()
        return ax

    def strip(self, x, y, w, h, a):
        a = np.atleast_2d(a)
        limit = max(np.abs(a).max(), 1e-8)
        return self.image(x,y,w,h,a, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)

    def panel(self, x, y, letter, title):
        self.text(x, y, letter, 15, GREY, True)
        self.text(x+4, y, title, 15, bold=True)

    def dot(self, x, y, s, color):
        self.ax.add_patch(Circle((x,y), 2.3, color=color))
        self.ax.text(x,y,s,va="center",ha="center",fontsize=12,color="white")


def architecture(t, rgb, after, depth, clouds, patches):
    p = Plate("An object-centric transition model for shelf retrieval",
              "Single action step   ·   Two object slots   ·   Tensor shapes omit the batch axis")
    p.panel(4,15,"a","Encode the current observation and a candidate action")
    p.text(4,21,"Appearance",12,BLUE,True)
    ax = p.image(4,25,12,10,rgb)
    for u in np.arange(7.5,128,8):
        ax.axvline(u,color="white",lw=.35,alpha=.65)
    for v in np.arange(5.5,96,6):
        ax.axhline(v,color="white",lw=.35,alpha=.65)
    p.arrow(17,30,21,30)
    p.module(22,24,35,12,"DINOv2-S/14  ·  frozen\nPatch projection + CLS + position\n12 × [self-attention + FFN]",ICE,BLUE)
    p.arrow(57.5,30,61,30)
    p.strip(62,24,11,12,patches.reshape(256,384))
    p.text(67.5,37,r"$P:\ 256\times384$",11,align="center")
    p.arrow(74,30,78,30)
    p.module(79,24,24,12,"Mask-weighted pool\nL2 normalize\nLinear 384 → 12",size=11.5)
    p.arrow(104,30,107,30)
    p.strip(108,28,15,4,t["appearance12"])
    p.text(115.5,33,r"$V:\ 2\times12$",11,align="center")
    p.text(4,42,"Spatial geometry",12,BLUE,True)
    p.image(4,46,12,10,np.ma.masked_equal(depth,0),cmap="viridis_r")
    p.arrow(17,51,21,51)
    p.module(22,45,35,12,"Mask at native resolution\nDepth × inverse intrinsics\nCamera → shelf transform",ICE,BLUE)
    p.arrow(57.5,51,61,51)
    ax = p.inset(62,45,11,12)
    for pts,c in zip(clouds,(BLUE,GOLD)):
        ax.scatter(pts[:,0],pts[:,1],s=2,c=c)
    ax.set_aspect("equal"); ax.axis("off")
    p.arrow(74,51,78,51)
    p.module(79,45,24,12,"Bounds + support\nPath-relative offsets\nObject identity",ICE,BLUE,11.5)
    p.arrow(104,51,107,51)
    p.strip(108,49,15,4,t["geometry16"])
    p.text(115.5,54,r"$G:\ 2\times16$",11,align="center")
    p.text(4,63,"Command",12,BLUE,True)
    p.text(4,68,"Push path\n+ wrist pose",11)
    p.arrow(17,72,21,72)
    p.module(22,66,35,12,"Type · parameters · station\nGoal bits · wrist XYZ · jaw gap\nCamera translation & rotation",ICE,BLUE)
    p.arrow(57.5,72,61,72)
    p.strip(62,70,11,4,t["command31"])
    p.text(67.5,75,r"$c:\ 31$",11,align="center")
    p.arrow(74,72,78,72)
    p.module(79,66,24,12,"Linear 31 → 32\nSiLU\nLinear 32 → 24",size=11.5)
    p.arrow(104,72,107,72)
    p.strip(108,70,15,4,t["action24"])
    p.text(115.5,75,r"$a:\ 24$  ·  broadcast",11,align="center")
    for y in (30,51,72):
        p.arrow(124,y,131,51,GREY)
    p.text(146.5,35,"Concatenate per object",13,bold=True,align="center")
    p.text(146.5,40,r"$X_i=[g_i\ \Vert\ v_i\ \Vert\ a]$",16,align="center")
    p.strip(133,49,29,5,t["fusion"])
    p.text(147.5,55,r"$X:\ 2\times52$",12,align="center")
    p.arrow(147.5,59,147.5,63)
    p.module(133,64,29,9,"Shared node MLP\n52 → 48 → 32")
    p.arrow(147.5,74,147.5,77)
    p.strip(138,78,19,4,t["h"])
    p.text(147.5,83,r"$H:\ 2\times32$",12,align="center")
    p.line(4,87,164,87)
    p.text(4,90,"b",15,GREY,True)
    p.text(8,90,r"$H_t$",18)
    p.arrow(13,93,18,93)
    p.module(19,89,27,8,"Flat MLP or graph")
    p.arrow(47,93,51,93)
    p.text(52,90,r"$H^\prime$",18)
    p.arrow(58,93,62,93)
    p.module(63,89,22,8,"Readout heads")
    p.arrow(86,93,90,93)
    p.text(91,90,r"$(\widehat{\Delta p},\ \hat{v},\ \hat{r})$",17)
    p.arrow(105,93,112,93)
    p.module(113,89,13,8,r"$\mathcal{L}$","#f6e9df",GOLD,17)
    p.arrow(135,93,127,93,GOLD,True)
    p.text(136,90,"Executed transition",13,GOLD,True)
    p.text(136,95,"Targets at training time",10.5,GOLD)
    return p


def predictors(t):
    p = Plate("Two predictors, one readout specification",
              "Independent training runs   ·   Both receive H with shape 2 × 32   ·   Each hidden MLP layer uses SiLU",100)
    p.panel(4,15,"a","Flat residual MLP")
    p.panel(86,15,"b","Directed message passing")
    p.line(82,15,82,52)
    p.text(4,22,"Fixed object order",11,GREY)
    p.dot(8,30,"B",BLUE); p.dot(8,41,"C",GOLD)
    p.arrow(11,30,18,34); p.arrow(11,41,18,36)
    p.module(19,30,16,10,"Flatten\n2 × 32 → 64",ICE,BLUE,11)
    p.arrow(35.5,35,39,35)
    p.module(40,30,20,10,"Mixer MLP\n64 → 64 → 64",size=11)
    p.arrow(60.5,35,65,35)
    p.text(66,32,r"$\oplus\, H$",17)
    p.text(64,40,"reshape to 2 × 32\nbefore addition",10,GREY)
    p.text(4,47,r"$H^\prime=H+\mathrm{reshape}_{2\times32}\!\left(\mathrm{mix}([h_B\,\Vert\,h_C])\right)$",14)
    p.dot(91,27,"B",BLUE); p.dot(91,40,"C",GOLD)
    p.arrow(92.5,29,92.5,37,GREY); p.arrow(89.5,38,89.5,30,GREY)
    p.text(99,23,"Directed edge · receiver first",11,GREY)
    p.module(99,28,25,12,"Edge MLP\n[receiver ∥ sender]\n64 → 32 → 32",size=11)
    p.arrow(95,34,98,34); p.arrow(125,34,129,34)
    p.module(130,28,25,12,"Update MLP\n[receiver ∥ message]\n64 → 48 → 32",size=11)
    p.text(157,31,r"$\oplus\,h_i$",15)
    p.text(86,47,r"$m_{j\to i}=E([h_i\,\Vert\,h_j]),\qquad h_i^\prime=h_i+U([h_i\,\Vert\,m_{j\to i}])$",14)
    p.line(4,55,164,55)
    p.panel(4,58,"c","Forecast"); p.panel(90,58,"d","Supervise with the executed transition")
    p.text(4,64,"Readout from updated object tokens",10,GREY)
    p.text(57,64,"Prediction",10,GREY)
    p.text(94,64,"Loss reduction",10,GREY)
    p.text(127,64,"Recorded target",10,GREY)
    rows = [
        (72,"Per object · linear 32 → 6","split into two XYZ triples",r"$\widehat{\Delta p}_i$  (m)",
         "Scaled MSE",r"$p_i^{t+1}-p_i^t$"),
        (81,"Per object · linear 32 → 1","visibility logit",r"$\sigma(\ell^v_i)$","BCE on logits",
         r"$1[\,|M_i^{t+1}|\geq12\,]$"),
        (90,"Both objects · MLP 64 → 24 → 1","one retrieval logit",r"$\sigma(\ell^r)$","BCE on grasps",
         r"$r_{t+1}\in\{0,1\}$")]
    for y,title,sub,pred,loss,target in rows:
        p.text(4,y-3,title,12,bold=True); p.text(4,y+.4,sub,10.5,GREY)
        p.arrow(43,y,54,y); p.text(57,y-2.4,pred,16)
        p.arrow(76,y,92,y); p.text(94,y-2,loss,12,GOLD)
        p.arrow(124,y,116,y,GOLD,True); p.text(127,y-2.6,target,15)
    p.text(4,96,"Motion gate     look = 0     ·     push = 0.10 × push triple     ·     grasp = 0.30 × grasp triple",11,GREY)
    return p


def evidence(t, rgb, after, depth, clouds, patches):
    p = Plate("A forward pass through the published checkpoint",
              "Held-out layout 7   ·   Right wrist view   ·   Forward push   ·   Test archive row 4",98)
    p.panel(4,15,"a","RGB patch support"); p.panel(58,15,"b","Measured shelf geometry")
    p.panel(115,15,"c","Observed consequence")
    ax = p.inset(6,22,43,31)
    ax.imshow(rgb,extent=(0,16,16,0), aspect="auto", interpolation="nearest")
    w = t["patch_weights"][1]
    for r,c in zip(*np.nonzero(w)):
        ax.add_patch(Rectangle((c,r),1,1,fill=False,edgecolor="#ffe7a0",lw=1.3))
    ax.set_xticks(range(0,17,2)); ax.set_yticks(range(0,17,2)); ax.tick_params(labelsize=8)
    ax.set_xlabel("DINO patch column",fontsize=10); ax.set_ylabel("Patch row",fontsize=10)
    ax = p.inset(57,22,49,30)
    for pts,c in zip(clouds,(BLUE,GOLD)):
        ax.scatter(1000*pts[:,0],1000*pts[:,1],s=4,color=c,alpha=.48)
    start,end = t["action_params_m"][:6].reshape(2,3)*1000
    ax.annotate("",end[:2],start[:2],arrowprops=dict(arrowstyle="-|>",color=INK,lw=2))
    mid = t["geometry16"][:,:2]*100
    ax.scatter(*mid.T,marker="+",s=75,c=INK)
    ax.plot([end[0],mid[1,0]],[end[1],mid[1,1]],ls="--",color=PURPLE)
    ax.text(-95,-10,"68.3 mm\nforward gap",fontsize=9,color=PURPLE)
    ax.set_aspect("equal",adjustable="box"); ax.set_xlim(-235,35); ax.set_ylim(-173,70)
    ax.set_xlabel("Shelf x (mm)",fontsize=10); ax.set_ylabel("Shelf y (mm)",fontsize=10)
    ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelsize=8)
    p.image(115,23,46,29,after)
    p.text(4,59,"5 patches overlap the cube on the resized RGB.",11,GREY)
    p.text(58,59,"Crosses mark visible-cloud midpoints.",11,GREY)
    p.text(115,59,"After the push, the cube falls below\n12 visible pixels in the wrist image.",11,GREY)
    p.line(4,68,164,68)
    p.panel(4,71,"d","Cube token through fusion")
    p.panel(95,71,"e","Predicted and measured translation")
    for x,width,d,label in [(4,24,t["geometry16"][1],"16 geometry"),(29,18,t["appearance12"][1],"12 appearance"),
                            (48,36,t["action24"],"24 action")]:
        p.strip(x,79,width,3,d); p.text(x,83,label,10,GREY)
    p.text(4,90,"Concatenate left to right → 52 inputs to the shared node MLP.",11)
    ax = p.inset(99,79,60,14)
    y = np.arange(2)
    ax.barh(y+.15,t["actual_delta_m"][:,1]*1000,height=.27,color="#b5c4c9",label="Measured")
    ax.barh(y-.15,t["prediction_m"][:,1]*1000,height=.27,color=GREEN,label="Predicted")
    ax.set_yticks(y,["Box","Cube"]); ax.invert_yaxis()
    ax.set_xlabel("Forward travel Δy (mm)",fontsize=10)
    ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelsize=9)
    ax.legend(loc="lower right",fontsize=9,frameon=False)
    return p


def backbone(t):
    p = Plate("Inside the frozen DINOv2 encoder",
              "Spatial indices survive the transformer. Object masks select and pool the contextualized tokens.",89)
    p.panel(4,15,"a","Patchify and contextualize")
    p.text(4,22,"224 × 224 RGB",12,BLUE,True)
    p.text(4,27,"16 × 16 patches\n14 × 14 × 3 per patch",12)
    p.arrow(25.5,30,27.7,30)
    p.module(28,24,22,13,"Linear 588 → 384\nAppend patch tokens\nafter CLS",ICE,BLUE,11)
    p.arrow(51,30,55,30)
    p.text(56,27,r"$+\ P_{\rm pos}$",17)
    p.text(55,35,"257 × 384",10,GREY)
    p.arrow(64,30,69,30)
    p.module(70,25,24,10,"LayerNorm\n6-head self-attention",ICE,BLUE,11)
    p.arrow(95,30,98,30); p.text(98.5,27,r"$\oplus$",17)
    p.arrow(69,28,99,27,BLUE,bend=-.35)
    p.module(104,25,21,10,"LayerNorm\n384 → 1536 → 384",ICE,BLUE,11)
    p.arrow(101.5,30,103.5,30); p.arrow(125,30,129,30); p.text(129,27,r"$\oplus$",17)
    p.arrow(102,28,130,27,BLUE,bend=-.35)
    p.line(69,37,133,37,BLUE); p.text(101,38,"× 12 transformer blocks · residual branches use LayerScale",10,BLUE,align="center")
    p.arrow(133,30,138,30)
    p.module(139,24,24,13,"Final LayerNorm\nDiscard CLS\n256 × 384",ICE,BLUE,11)
    p.line(4,44,164,44)
    p.panel(4,47,"b","Read the five tokens supported by the cube mask")
    w = t["patch_weights"][1]
    ax = p.inset(5,55,35,24)
    ax.barh(np.arange(5), w[w>0],color=GOLD)
    ax.set_yticks(np.arange(5), [f"({r}, {c})" for r,c in np.argwhere(w>0)])
    for j,n in enumerate(w[w>0]):
        ax.text(n+3,j,str(n),va="center",fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0,200)
    ax.set_xlabel("Cube pixels per 14 × 14 patch"); ax.spines[["top","right"]].set_visible(False)
    p.text(47,54,"Corresponding token rows",12,bold=True)
    p.strip(47,61,39,12,t["cube_patch_tokens"])
    p.text(66.5,75,"5 × 384 signed activations",11,GREY,align="center")
    p.arrow(87,67,92,67)
    p.module(93,61,24,12,"Weighted average\nL2 normalize",ICE,BLUE)
    p.arrow(118,67,122,67)
    p.strip(123,65,15,4,t["pooled384"][1])
    p.text(130.5,71,r"$e_C:\ 384$",12,align="center")
    p.arrow(139,67,143,67)
    p.module(144,62,19,10,"Trainable affine\n384 → 12",size=11)
    p.text(47,82,"Warm / cool = positive / negative. Each strip uses its own symmetric color scale.",10,GREY)
    return p


def render():
    args = trace()
    t = args[0]
    names = ("architecture","vision_encoder","worked_push","predictors")
    figures = (architecture(*args), backbone(t), evidence(*args), predictors(t))
    with PdfPages(OUTPUT / "architecture_plates.pdf") as pdf:
        for name, plate in zip(names, figures):
            plate.fig.savefig(OUTPUT / f"{name}.png", dpi=165)
            pdf.savefig(plate.fig)
            plt.close(plate.fig)
    (OUTPUT / "row4.json").write_text(json.dumps(t, default=lambda a: np.asarray(a).tolist(),
                                                  indent=1)+"\n", encoding="utf-8")


if __name__ == "__main__":
    render()
