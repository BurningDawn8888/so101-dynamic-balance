"""Read-only inputs. Offline A/B audit, no Isaac, camera or robot dependencies."""
import csv
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain, _rpy_to_mat

OUT = ROOT / "docs/so101_ab"
REAL = ROOT / "logs/real"
RUNS = ["live_20261215_104932_775013", "j5_negative_20261215_105903_924140",
        "live_20261215_110910_408261"]
J = "wrist_roll"


def table(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(name):
    path = REAL/"so101_wrist_frames"/(name+".jsonl")
    s = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    assert s[-1]["event"] == "end"
    def events(kind):
        return [r for r in s if r["event"] == kind]
    c, b = events("control"), events("camera")
    t, u, q = np.array([(r["t_s"],r["command_deg"][J],r["measured_deg"][J]) for r in c]).T
    bt, x, y = np.array([(r["frame_s"],r["x_mm"],r["y_mm"]) for r in b]).T
    age = [1000*(r["t_s"]-r["frame_s"]) for r in c if r["frame_s"] is not None]
    latency = np.array([r["t_s"]-r["frame_s"] for r in b])*1000
    timing = dict(run=name, camera_hz=1/np.diff(bt).mean(),control_hz=1/np.diff(t).mean(),
                  control_gap_p95_ms=np.percentile(np.diff(t),95)*1000,
                  publish_ms_p50=np.median(latency),publish_ms_p95=np.percentile(latency,95),
                  feedback_age_ms_p50=np.median(age),feedback_age_ms_p95=np.percentile(age,95),
                  camera_frames=len(b),controls=len(c),sent=len(events("send_returned")),
                  min_markers=min(r["markers"] for r in b))
    print("timing",name,np.round(list(timing.values())[1:],2))
    # Use the original send timestamp for the input, control rows for encoder readback.
    writes = events("send_returned")
    wt = np.array([0]+[r["t_s"] for r in writes])
    wu = np.array([s[0]["base_deg"][J]]+[r["targets_deg"][J+".pos"] for r in writes])
    assert np.allclose(wu[np.searchsorted(wt,t,side="right")-1],u,atol=.11)
    return dict(name=name,t=t,u=u,q=q,bt=bt,x=x,y=y,timing=timing,wt=wt,wu=wu,rows=c,frames=b)


def geometry():
    chain = UrdfChain(spec.PADDLE_PROTO_URDF,"paddle")
    assert tuple(chain.joint_names)==tuple(spec.ARM_JOINT_NAMES)
    def gravity(q):
        return -chain.fk(q)[2,:3]
    poses = dict(zero=np.zeros(5),old_policy=np.array([-.01735,.25359,-.31131,.0266,.03499]),
                 direct=np.radians([3.164835,-47.604396,40.747253,21.582418,87.692308]))
    result = []
    for name,q in poses.items():
        g = gravity(q)
        angle = np.degrees(np.arccos(-g[2]))
        print(name,"tilt",angle)
        for i in (3,4):
            for sign in (-1,1):
                dg = gravity(q+np.eye(5)[i]*np.radians(sign))-g
                result.append(dict(pose=name,tilt_deg=angle,joint=i+1,step_deg=sign,
                                   downhill_dx_g=dg[0],downhill_dy_g=dg[1]))
                if name=="zero":
                    assert sign*dg[i-3]>.017
    table("fk.csv",result)
    # A vertex inside the sphere proves overlap; positive vertex clearance alone
    # cannot rule out triangle contact or differences in PhysX convex meshes.
    xml = ET.parse(spec.PADDLE_PROTO_URDF)
    samples = []
    for name in ("gripper_link","moving_jaw_so101_v1_link"):
        part = UrdfChain(spec.PADDLE_PROTO_URDF,name)
        q = [spec.PADDLE_GRIPPER_CLOSED if j=="gripper" else 0 for j in part.joint_names]
        transform = np.linalg.inv(chain.fk(poses["zero"])) @ part.fk(q)
        for node in xml.findall(f"./link[@name='{name}']/collision"):
            mesh = node.find("geometry/mesh")
            data = (spec.ASSET_ROOT/mesh.get("filename")).read_bytes()
            vertices = np.frombuffer(data,offset=84,dtype="(3,)f4,(3,3)f4,u2")["f1"].reshape(-1,3)
            origin = node.find("origin")
            xyz,rpy = [np.fromstring(origin.get(key),sep=" ") for key in ("xyz","rpy")]
            local = vertices @ _rpy_to_mat(*rpy).T + xyz
            samples.append((local@transform[:3,:3].T+transform[:3,3])*1000)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.concatenate(samples))
    rows = []
    for x,y in itertools.product(range(-45,46,5),repeat=2):
        gap = tree.query([x,y,21])[0]-20
        rows.append(dict(x_mm=x,y_mm=y,vertex_gap_mm=gap))
    table("clearance.csv",rows)
    print("jaw", [r for r in rows if r["x_mm"]==r["y_mm"]==0],
          sum(r["vertex_gap_mm"]<0 for r in rows),
          [r for r in rows if np.hypot(r["x_mm"],r["y_mm"])<=10 and r["vertex_gap_mm"]<0])
    for f in sorted(REAL.glob("*/*ball*.json")):
        d = json.loads(f.read_text())
        j = d.get("joint","wrist_flex")
        a = np.array([(r["t"],r.get("j4_deg",r.get("joint_deg"))-d["home_deg"][j],
                       r["ball_x_mm"],r["ball_y_mm"]) for r in d["samples"]])
        print(f.stem,"Hz, peak, start, end",1/np.diff(a[:,0]).mean(),a[:,1].max(),a[0,2:],a[-1,2:])


def interface(d):
    """Causal example: previous completed control and frames published by decision time."""
    frames = d["frames"]
    out = []
    keys = ["wrist_flex",J]
    ref = np.array([d["rows"][0]["measured_deg"][k] for k in keys])
    base = np.array([d["rows"][0]["command_deg"][k] for k in keys])
    for i,r in enumerate(d["rows"][:-1]):
        now = r["t_s"]
        recent = [b for b in frames if b["t_s"]<=now][-5:]
        if len(recent)<5 or not i:
            continue
        b = recent[-1]
        age = now-b["frame_s"]
        if age>.15:
            continue
        prev = d["rows"][i-1]
        q,u = [np.array([r[key][k] for k in keys]) for key in ("measured_deg","command_deg")]
        now_q = np.array([prev["measured_deg"][k] for k in keys])
        p = np.array([[v["y_mm"],v["x_mm"]] for v in recent])*.001
        v = (p[-1]-p[0])/(b["frame_s"]-recent[0]["frame_s"])
        obs = np.r_[p[-1],v,np.radians(np.r_[q-ref,(q-now_q)/(now-prev["t_s"]),u-base]),age,1.]
        assert obs.shape==(12,) and np.isfinite(obs).all()
        # Independent scalar check of axis order and inverse command scaling.
        assert np.allclose(obs[:2]*1000,[b["y_mm"],b["x_mm"]])
        assert np.allclose(base+np.degrees(obs[8:10]),u)
        # Independent scalar reference in deployment units vs SI training adapter.
        first = recent[0]
        expected = [(b[k]*.001) for k in ("y_mm","x_mm")]
        expected += [(b[k]-first[k])*.001/(b["frame_s"]-first["frame_s"]) for k in ("y_mm","x_mm")]
        for field,ref_row,scale in (("measured_deg",d["rows"][0],1),
                                    ("measured_deg",prev,now-prev["t_s"]),
                                    ("command_deg",d["rows"][0],1)):
            expected.extend((r[field][k]-ref_row[field][k])*np.pi/(180*scale) for k in keys)
        np.testing.assert_allclose(obs,expected+[age,1],atol=1e-7)
        out.append(dict(run=d["name"],t_s=now,**dict(zip(
            "x_m y_m vx_m_s vy_m_s q4_rad q5_rad dq4_rad_s dq5_rad_s u4_rad u5_rad age_s valid".split(),obs))))
    return out


def servo(d, params):
    """Delayed command with asymmetric play, in degrees. Fit effective response only."""
    lag,down,up = params.T
    pos = np.full(len(params),d["q"][0])
    trace = []
    for t in d["t"]:
        target = d["wu"][np.searchsorted(d["wt"],t-lag,side="right").clip(1)-1]
        pos = np.clip(pos,target-up,target+down)
        trace.append(pos)
    return np.array(trace)


def ball(t,angle,start,params):
    """1D rolling surrogate. Stationary breakaway and moving resistance are separate."""
    threshold,k,resist = params.T
    x = np.full(len(params),float(start))
    v = np.zeros_like(x)
    trace = [x.copy()]
    for dt,a in zip(np.diff(t),angle):
        stuck = (abs(v)<1.e-8) & (abs(a)<=threshold)
        free = v+dt*k*a
        v = np.where(stuck,0,np.sign(free)*np.maximum(0,abs(free)-dt*k*resist))
        x = x+v*dt
        trace.append(x)
    return np.array(trace)


def simulate(d,params):
    time = d["bt"]
    # Score through first approach to the rim, never fit impact or rebound.
    n = next((i+1 for i,x in enumerate(d["x"]) if abs(x)>=55),len(time))
    grid = np.arange(time[0],time[n-1]+.005,.005)
    a = np.interp(grid,d["t"],d["q"])-d["q"][0]
    pred = ball(grid,a,np.median(d["x"][:10]),params)
    return np.array([np.interp(time[:n],grid,col) for col in pred.T]).T


def search(best):
    # Symmetric rate-limited negative then positive pulses, return by 5 seconds.
    grid = np.arange(0,5.001,.01)
    # These are hypotheses, not identified bounds. Perfect actuator is an optimistic case.
    params = np.array(list(itertools.product((1.5,2.,2.5,3.,round(best[0],2)),
                                              (60.,100.,140.),(0.,.5,1.,1.4))))
    rows = [dict(threshold=h,gain=k,resistance=r,trials=0,moved=0,rim=0,success=0)
            for h,k,r in params]
    for peak in np.arange(.5,4.51,.125):
        for brake in np.arange(0,2.51,.25):
            if peak+brake>4.85:
                continue
            u = np.interp(grid,[0,peak/2,peak+brake/2,peak+brake,5],[0,-peak,brake,0,0])
            assert np.abs(np.diff(u)).max()<=.020001
            x = ball(grid,u,40,params)
            moved = x.min(0)<35
            rim = abs(x).max(0)>=55
            ok = (abs(x[-101:]).max(0)<=10) & (abs(np.diff(x[-101:],axis=0)).max(0)<=.15) & ~rim
            for i,row in enumerate(rows):
                row["trials"]+=1
                for key,mask in (("moved",moved),("rim",rim),("success",ok)):
                    row[key]+=int(mask[i])
    print("screen",len(rows),rows[0]["trials"],sum(r["success"] for r in rows))
    print([r for r in rows if r["success"]][:4])
    table("screen.csv",rows)


def plot(runs):
    im = Image.new("RGB",(1500,810),"white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",21)
    def label(x,y,s,color="#182f45"):
        draw.text((x,y),s,font=font,fill=color)
    label(30,12,"SO-101    /    J5 replay                                  blue = measured", "#1357ad")
    label(775,12,"orange = predicted", "#cc5900")
    label(1030,12,"gray = command", "#737d88")
    for col,d in enumerate(runs):
        left = 80+col*490
        label(left,66,["10:49   fit   /   still","10:59   fit   /   roll","11:09   held out   /   overshoot"][col])
        start = d["bt"][0]
        duration = d["bt"][-1]-start
        for row,(low,high,title) in enumerate([(-5,1,"J5 displacement (deg)"),(-85,55,"Ball x (mm)")]):
            top = 155+row*315
            label(left,top-37,title)
            def pt(t,y):
                return left+390*(t-start)/duration,top+220*(high-y)/(high-low)
            for tick in [low,0,high]:
                x,y = pt(start,tick)
                draw.line((x,y,x+390,y),fill="#ccd7df")
                label(left-47,y-13,str(tick))
            for sec in range(int(duration)+1):
                x,y = pt(start+sec,low)
                label(x-5,y+7,str(sec))
            def line(t,v,color):
                draw.line([pt(z,a) for z,a in zip(t,v) if z>=start],fill=color,width=4)
            if not row:
                line(d["t"],d["u"]-d["u"][0],"#9da5b0")
                line(d["t"],d["q"]-d["q"][0],"#1357ad")
                line(d["t"],d["servo"]-d["q"][0],"#d26112")
            else:
                line(d["bt"],d["x"],"#1357ad")
                line(d["bt"],d["ball"],"#d26112")
    label(40,758,"Seconds from first frame in each run. Ball prediction uses measured J5 and ends at first observed rim approach.")
    im.save(OUT/"replay.png")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    geometry()
    runs = [load(n) for n in RUNS]
    table("timing.csv",[d["timing"] for d in runs])
    observations = [r for d in runs for r in interface(d)]
    print("obs",len(observations))
    table("observations.csv",observations)
    actions = []
    for action in itertools.product([-1,0,1],repeat=2):
        for prev in itertools.product([-5,0,5],repeat=2):
            target = np.radians(5)*np.array(action)
            old = np.radians(prev)
            new = np.degrees(old+np.clip(target-old,-np.radians(.1),np.radians(.1)))
            expected = [max(p-.1,min(p+.1,5*a)) for p,a in zip(prev,action)]
            np.testing.assert_allclose(new,expected,atol=1e-7)
            actions.append(dict(a4=action[0],a5=action[1],prev4=prev[0],prev5=prev[1],
                                next4_deg=new[0],next5_deg=new[1]))
    table("actions.csv",actions)
    grid = np.array(list(itertools.product(np.arange(0,.251,.025),np.arange(0,1.51,.1),np.arange(0,1.51,.1))))
    bp = np.array(list(itertools.product(np.arange(1,4.01,.05),[40,60,80,100,120,140],[0,.25,.5,.75,1.])))
    def mse(y,p):
        return np.mean((y[:len(p),None]-p)**2,axis=0)
    def fit(params,loss):
        near = params[loss<=loss.min()*1.1+1e-10]
        print("best",params[loss.argmin()],"10% set",len(near),near.min(0),near.max(0))
        return params[[loss.argmin()]]
    sp = fit(grid,sum(mse(d["q"],servo(d,grid)) for d in runs[:2]))
    best = fit(bp,sum(mse(d["x"],simulate(d,bp)) for d in runs[:2]))
    metrics = []
    for d in runs:
        d["servo"] = servo(d,sp)[:,0]
        d["ball"] = simulate(d,best)[:,0]
        n = len(d["ball"])
        def when(x,threshold):
            return next((round(t-d["bt"][0],3) for t,v in zip(d["bt"],x) if v<=threshold),None)
        row = dict(run=d["name"],servo_rmse_deg=np.sqrt(np.mean((d["servo"]-d["q"])**2)),
                   ball_rmse_mm=np.sqrt(np.mean((d["ball"]-d["x"][:n])**2)),
                   obs_onset=when(d["x"],d["x"][0]-5),sim_onset=when(d["ball"],d["x"][0]-5),
                   obs_cross=when(d["x"],0),sim_cross=when(d["ball"],0),
                   obs_end=d["x"][n-1],sim_end=d["ball"][-1])
        print(row)
        metrics.append(row)
    table("metrics.csv",metrics)
    plot(runs)
    search(best[0])


if __name__ == "__main__":
    main()
