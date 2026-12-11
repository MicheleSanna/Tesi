# pilota automatico lungo un percorso + misura delle compenetrazioni sonda / collider:
#   python deep2.py VARIANTE FILE_PERCORSI PERCORSO [MAX_AZIONI] [PARAM=valore ...] [P_campo=valore ...]
# Compenetrazione di una sfera = raggio - distanza (con segno) del centro dalla superficie che
# collide (positiva verso il lume). "Attraversata" = centro dall'altra parte della superficie.
import sys, os, time, math, dataclasses, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from load_real import load_scene
variant, pfile, ip = sys.argv[1], sys.argv[2], int(sys.argv[3])
NA = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
over = dict(kv.split("=", 1) for kv in sys.argv[5:])
pargs = {k[2:]: eval(v) for k, v in over.items() if k.startswith("P_")}
sm = load_scene(variant, **{k: v for k, v in over.items() if not k.startswith("P_")})
_sp = sm.scope_params
sm.scope_params = lambda r: dataclasses.replace(_sp(r), **pargs)
import Sofa, Sofa.Simulation, airway_tree
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
from contact_monitor import _constraint_matrix

path = np.load(os.path.join(HERE, pfile), allow_pickle=True)["paths"][ip]
root = Sofa.Core.Node("root")
sm.createScene(root, with_visual=False, with_camera=False)
Sofa.Simulation.init(root)
ctrl = root.ScopeController; sc = ctrl.scope; cm = root.ContactMonitor; sol = root.constraintSolver
sub = sm.CONTROL_SUBSTEPS
radius = sc.params.radius

tc = root.TreeContact
TREE = tc.tree
def tree_pen(col):
    """compenetrazione della superficie di ogni sfera nella parete del tubo (dist - clear) e
    sfere col centro fuori dal tubo (dist > r)"""
    m, best, _ = airway_tree.margins(col, tc.nodes(), TREE, tc.clear)
    pen = -m
    outside = np.isfinite(pen) & (pen > np.maximum(TREE.radius[best] - tc.clear[best], radius))
    return np.where(np.isfinite(pen), pen, -np.inf), outside
print(f"### {variant} {pfile} percorso {ip}: {len(path)} mm, albero {len(TREE.radius)} segmenti, "
      f"dt {sm.DT*1000:g} ms x {sub}, cavo {sc.params.cable_model}, rigidi {sm.LUNG_RIGID}", flush=True)
a_now = 0
mouth = np.array(ctrl.dofs.position.value)[-1, :3]          # punta all'inizio (davanti all'imboccatura)
ins_axis = sc.axis / np.linalg.norm(sc.axis)
STRESS = bool(int(os.environ.get("STRESS", "0")))
rng = np.random.default_rng(ip)
stress_dir = np.zeros(2)
LOOK, GAIN = 8, 0.35
i_cur, best, best_t, backing, backups = 0, 0, 0, 0, 0
status = "limite azioni"
hist = collections.deque(maxlen=12)
pen_max, pen_where, n_cross_steps, n_deep_steps, first_cross = 0.0, None, 0, 0, None
cross_events = []
deep_feat = collections.Counter()
t0 = time.time()
for a in range(NA):
    Pn = np.array(ctrl.dofs.position.value)
    tip = Pn[-1, :3]; rot = R.from_quat(Pn[-1, 3:7])
    lo_i, hi_i = max(0, i_cur - 10), min(len(path), i_cur + 40)
    i_cur = lo_i + int(np.argmin(np.linalg.norm(path[lo_i:hi_i] - tip, axis=1)))
    if i_cur > best + 2: best, best_t = i_cur, a
    if i_cur >= len(path) - 3:
        status = "arrivato in fondo"; break
    target = path[min(len(path) - 1, i_cur + LOOK)]
    d = rot.inv().apply(target - tip)
    ez, ey = math.atan2(d[2], d[0]), math.atan2(d[1], d[0])
    err = math.hypot(ez, ey)
    k = GAIN / (math.pi * sm.BEND_STEP)
    cmd_ud, cmd_lr = np.clip([k * ez, k * ey], -1, 1)
    adv = 1.0 if err < 0.35 else 0.3
    if STRESS and (a % 120) >= 80 and not backing:
        # maltrattamento: leve a fondo corsa (verso a caso, fisso per 40 azioni) e spinta piena
        if (a % 120) == 80:
            stress_dir = rng.choice([-1.0, 1.0], 2)
        cmd_ud, cmd_lr = stress_dir; adv = 1.0
    if backing:
        backing -= 1; adv = -1.0
        cmd_ud = -np.sign(ctrl.levers[0]) * 0.5; cmd_lr = -np.sign(ctrl.levers[1]) * 0.5
    elif a - best_t > 150:
        backups += 1; best_t = a; backing = 40
        if backups > 4:
            status = "bloccato"; break
    for _ in range(sub):
        ctrl.set_command(adv, 0.0, cmd_ud, cmd_lr)
        Sofa.Simulation.animate(root, root.dt.value)
    a_now = a
    col_all = np.array(sc.col_dofs.position.value)
    pen, outside = tree_pen(col_all)
    worst = int(np.argmax(pen)); crossed = np.flatnonzero(outside)
    J = _constraint_matrix(sc.col_dofs)
    nc = len(np.unique(J.nonzero()[0])) // 3 if J is not None and J.nnz else 0
    v = np.linalg.norm(np.array(ctrl.dofs.velocity.value)[:, :3], axis=1)
    F = cm.last.magnitudes
    hist.append(f"   a{a} s {i_cur} accesi {tc.n_active} nc {nc} it {sol.currentIterations.value} F {cm.last.total_force:.2f} "
                f"Fmax {F.max():.2f}@{int(F.argmax())} v_punta {v[-1]:.3f} vmax {v.max():.3f}@{int(v.argmax())} "
                f"pen_max {pen[worst]*1000:.2f}mm@sfera{worst} attivi {tc.n_active} F_sfera {F[worst]:.3f} attraversate {[int(c) for c in crossed]} "
                f"leve {ctrl.levers[0]:+.2f} {ctrl.levers[1]:+.2f}")
    if pen[worst] > pen_max: pen_max, pen_where = pen[worst], (a, worst, i_cur)
    if (pen > 0.5e-3).any():
        n_deep_steps += 1
    if len(crossed):
        n_cross_steps += 1
        if first_cross is None:
            first_cross = a
            print(f"!!! azione {a}: sfere {[int(c) for c in crossed]} col centro fuori dal tubo (percorso {i_cur} mm). Ultimi passi:", flush=True)
            for line in hist: print(line, flush=True)
        cross_events.append((a, len(crossed), i_cur))
    if a % 20 == 0:
        print(f"{a:5d} s {i_cur:4d}/{len(path)} mm  err {math.degrees(err):5.1f}  nc {nc:3d}  F {cm.last.total_force:7.2f} N  "
              f"it {sol.currentIterations.value:4d} accesi {tc.n_active:4d}  v {v.max():.3f}  pen_max {pen[worst]*1000:5.2f} mm  oltre {len(crossed)}", flush=True)
    if not np.isfinite(v.max()) or v.max() > 3:
        status = "ESPLOSA"; break
    if ctrl.insertion >= ctrl.max_insertion - 1e-4:
        status = "fine corsa"; break
segs = []
for e in cross_events:
    if segs and e[0] - segs[-1][1] <= 3: segs[-1][1] = e[0]; segs[-1][2] = max(segs[-1][2], e[1])
    else: segs.append([e[0], e[0], e[1], e[2]])
print(f"### esito: {status} | percorso {i_cur}/{len(path)} mm | azioni {a+1} | compenetrazione max "
      f"{pen_max*1000:.2f} mm (azione {pen_where[0] if pen_where else '-'}, sfera {pen_where[1] if pen_where else '-'}) | "
      f"passi con >0.5 mm {n_deep_steps} | passi con sfere col centro fuori dal tubo {n_cross_steps} in {len(segs)} episodi "
      f"{[(s[0], s[1], s[2], s[3]) for s in segs[:8]]} | elemento piu' vicino nei passi >0.5 mm {dict(deep_feat)} | {time.time()-t0:.0f} s", flush=True)
