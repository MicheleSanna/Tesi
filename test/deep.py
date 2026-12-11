# pilota automatico lungo un percorso delle vie aeree:
#   python deep.py VARIANTE PERCORSO [MAX_AZIONI] [PARAM=valore ...] [P_campo=valore ...]
# PARAM = parametri di scene_maze.py, P_campo = campi di bronchoscope.ScopeParams.
# Env: CAREFUL=1 pilota prudente (arretra se la punta si ripiega o spinge forte),
#      DETAIL=N stampa ogni passo di simulazione dall'azione N in poi.
# Un'azione = DT_REF (CONTROL_SUBSTEPS passi). Sterzo con le due leve (4 cavi), avanzamento costante.
import sys, os, time, math, dataclasses, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from load_real import load_scene
variant, ip = sys.argv[1], int(sys.argv[2])
NA = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
over = dict(kv.split("=", 1) for kv in sys.argv[4:])
pargs = {k[2:]: eval(v) for k, v in over.items() if k.startswith("P_")}
sm = load_scene(variant, **{k: v for k, v in over.items() if not k.startswith("P_")})
_sp = sm.scope_params
sm.scope_params = lambda r: dataclasses.replace(_sp(r), **pargs)
import Sofa, Sofa.Simulation
from scipy.spatial.transform import Rotation as R
from contact_monitor import _constraint_matrix

data = np.load(os.path.join(HERE, f"paths_{variant}.npz"), allow_pickle=True)
lumen, lo, h, dist = data["lumen"], data["lo"], float(data["h"]), data["dist"]
path = data["paths"][ip]
shape = np.array(lumen.shape)

def clearance(p):
    """distanza dalla parete del lume [m] (0 = fuori dal lume) nei punti p (N, 3)."""
    g = np.round((np.atleast_2d(p) - lo) / h).astype(int)
    ok = (g >= 0).all(1) & (g < shape).all(1)
    out = np.zeros(len(g)); gg = g[ok]
    out[ok] = dist[gg[:, 0], gg[:, 1], gg[:, 2]]
    return out

root = Sofa.Core.Node("root")
sm.createScene(root, with_visual=False, with_camera=False)
Sofa.Simulation.init(root)
ctrl = root.ScopeController; sc = ctrl.scope; cm = root.ContactMonitor; sol = root.constraintSolver
sub = sm.CONTROL_SUBSTEPS
print(f"### {variant} percorso {ip}: {len(path)} mm, dt {sm.DT*1000:g} ms x {sub}, lume solo {sm.LUNG_LUMEN_ONLY}, "
      f"cavo {sc.params.cable_model}, collider {sc.params.collider}, rigidi {sm.LUNG_RIGID}", flush=True)

LOOK = 8            # [mm] punto del percorso da inseguire, davanti alla punta
GAIN = 0.35
CAREFUL = bool(int(os.environ.get("CAREFUL", "0")))
DETAIL = int(os.environ.get("DETAIL", "100000"))
i_cur, best, best_t, backing, backups, careful_n, fprev = 0, 0, 0, 0, 0, 0, 0.0
first_out = None
status = "limite azioni"
contacts_sum = 0; contacts_n = 0; ms_sum = 0.0
t0 = time.time()
for a in range(NA):
    P = np.array(ctrl.dofs.position.value)
    tip = P[-1, :3]; rot = R.from_quat(P[-1, 3:7])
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
    if CAREFUL and not backing and (err > math.radians(70) or fprev > 1.0):
        backing = 15; careful_n += 1              # punta ripiegata o spinta forte: indietro
    if backing:                                   # indietro di qualche mm con le leve rilasciate
        backing -= 1; adv = -1.0
        cmd_ud = -np.sign(ctrl.levers[0]) * 0.5; cmd_lr = -np.sign(ctrl.levers[1]) * 0.5
    elif a - best_t > 150:
        backups += 1; best_t = a; backing = 40
        if backups > 4:
            status = "bloccato"; break
    ts = time.time(); itmax = 0; ncmax = 0; fmax = 0.0
    for _ in range(sub):
        ctrl.set_command(adv, 0.0, cmd_ud, cmd_lr)
        Sofa.Simulation.animate(root, root.dt.value)
        itmax = max(itmax, sol.currentIterations.value)
        J = _constraint_matrix(sc.col_dofs)
        nc = len(np.unique(J.nonzero()[0])) // 3 if J is not None and J.nnz else 0
        ncmax = max(ncmax, nc); fmax = max(fmax, cm.last.total_force)
        if a >= DETAIL:
            PP = np.array(ctrl.dofs.position.value); VV = np.array(ctrl.dofs.velocity.value)[:, :3]
            sp = np.linalg.norm(VV, axis=1)
            ten = ctrl.get_cable_tensions(); hf, _ = ctrl.get_coupling_load()
            print(f"   sub a{a} it {sol.currentIterations.value:4d} nc {nc:3d} F {cm.last.total_force:8.3f} "
                  f"v_punta {sp[-1]:.3f} vmax {sp.max():.3f} spinta {hf:+.3f} cavi "
                  + " ".join(f"{k_[:2]}{t:5.2f}" for k_, t in ten.items())
                  + f" clear_punta {clearance(PP[-1:, :3])[0]*1000:.2f}", flush=True)
    ms = 1000 * (time.time() - ts) / sub
    fprev = cm.last.total_force
    if ncmax: contacts_sum += ncmax; contacts_n += 1
    ms_sum += ms
    col = np.array(sc.col_dofs.position.value)
    v = np.linalg.norm(np.array(ctrl.dofs.velocity.value)[:, :3], axis=1).max()
    inside = col[:, 1] > 0.005                     # punti oltre l'imboccatura (gli altri sono nel tubo)
    out = int((clearance(col[inside]) == 0).sum())
    if out and first_out is None:
        first_out = a
        print(f"!!! azione {a}: {out} punti del collider fuori dal lume (punta a {i_cur} mm del percorso)", flush=True)
    if a % 10 == 0 or out:
        print(f"{a:5d} s {i_cur:4d}/{len(path)} mm  diam {2*clearance(tip)[0]*1000:4.1f} mm  err {math.degrees(err):5.1f} deg  "
              f"leve {ctrl.levers[0]:+.2f} {ctrl.levers[1]:+.2f}  ins {ctrl.insertion*1000:5.1f}  contatti {ncmax:3d}  "
              f"F {fmax:7.2f} N  it {itmax:4d}  v {v:.3f}  fuori {out}  {ms:4.0f} ms/passo", flush=True)
    if not np.isfinite(v) or v > 3:
        status = "ESPLOSA"; break
    if ctrl.insertion >= ctrl.max_insertion - 1e-4:
        status = "fine corsa"; break
print(f"### esito: {status} | percorso {i_cur}/{len(path)} mm | azioni {a+1} | prima uscita dal lume: "
      f"{first_out} | arretramenti {backups} prudenti {careful_n} | contatti medi {contacts_sum/max(contacts_n,1):.0f} | "
      f"{ms_sum/(a+1):.0f} ms/passo | {time.time()-t0:.0f} s", flush=True)
