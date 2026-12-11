# percorsi lungo l'asse delle vie aeree, dall'imboccatura ai bronchi piu' profondi percorribili
# dalla sonda: python airway_paths.py VARIANTE MODO [K]
#   MODO = lung   (lume dei polmoni realistici, facce etichettate)
#          tubes  (lume dei tubi pieni del collider semplificato)
#          cavity (polmoni3.0: cavita' racchiusa dalla mesh, senza etichette)
#   -> paths_VARIANTE_MODO.npz: lumen mask (voxel), origine, h, dist (m), percorsi (lista di Nx3 m)
import sys, os, time, math, io, contextlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_real import load_scene
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

variant, mode = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
sm = load_scene(variant)
import mesh_utilities, meshio
t0 = time.time()
mesh = mesh_utilities.load_labeled_tet_mesh(sm.MESH_FILE, sm.MESH_SCALE)
up = np.zeros(3); up[sm.UP_AXIS] = 1.0
q0 = R.from_rotvec(up * math.radians(sm.PROBE_START_YAW_DEG)).as_quat()
axis = R.from_quat(q0).apply([1.0, 0.0, 0.0])
points = mesh.points
place = lambda p: np.asarray(p, dtype=float)
with contextlib.redirect_stdout(io.StringIO()):
    if sm.MESH_ALIGN_TRACHEA:
        points, start, place = sm.align_trachea(mesh, axis, up)
if sm.MESH_ROTATION_DEG:
    turn = R.from_rotvec(up * math.radians(sm.MESH_ROTATION_DEG)); points = turn.apply(points)
    place = (lambda f, r: lambda p: r.apply(f(p)))(place, turn)
if sm.MESH_UPSIDE_DOWN:
    flip = R.from_rotvec([0.0, math.pi, 0.0]); points = flip.apply(points)
    place = (lambda f, r: lambda p: r.apply(f(p)))(place, flip)
r = sm.PROBE_RADIUS
start = -axis * 2 * r if sm.MESH_ALIGN_TRACHEA else np.asarray(sm.PROBE_START, dtype=float)

if mode == "lung":
    V = points[mesh.triangles[np.isin(mesh.tri_tags, sm.LUMEN_FACE_TAGS)]]
elif mode == "tubes":
    p = os.path.join(os.path.dirname(sm.MESH_FILE), "..", os.path.dirname(os.path.dirname(sm.AIRWAY_COLLIDER_FILE)), "tubi", "tubi.obj")
    p = os.path.join(os.path.dirname(os.path.abspath(sm.__file__)), "assets",
                     os.path.dirname(os.path.dirname(sm.AIRWAY_COLLIDER_FILE)), "tubi", "tubi.obj")
    m = meshio.read(p)
    V = place(np.asarray(m.points) * sm.MESH_SCALE)[m.cells_dict["triangle"]]
elif mode == "cavity":
    V = points[mesh_utilities.boundary_triangles(mesh.tets, points)]
else:
    raise SystemExit(f"modo sconosciuto {mode}")
h = 0.5e-3 if mode != "cavity" else 0.25e-3
lo = V.reshape(-1, 3).min(0) - 2 * h; hi = V.reshape(-1, 3).max(0) + 2 * h
shape = np.ceil((hi - lo) / h).astype(int) + 1
print("griglia", shape, f"{np.prod(shape)/1e6:.0f} Mvoxel")

# scanline lungo x: intersezioni delle rette (y_j, z_k) con i triangoli -> parita'
ys = lo[1] + h * np.arange(shape[1]); zs = lo[2] + h * np.arange(shape[2])
P0, P1, P2 = V[:, 0], V[:, 1], V[:, 2]
jmin = np.ceil((np.minimum(np.minimum(P0[:, 1], P1[:, 1]), P2[:, 1]) - lo[1]) / h).astype(int)
jmax = np.floor((np.maximum(np.maximum(P0[:, 1], P1[:, 1]), P2[:, 1]) - lo[1]) / h).astype(int)
kmin = np.ceil((np.minimum(np.minimum(P0[:, 2], P1[:, 2]), P2[:, 2]) - lo[2]) / h).astype(int)
kmax = np.floor((np.maximum(np.maximum(P0[:, 2], P1[:, 2]), P2[:, 2]) - lo[2]) / h).astype(int)
J, Kk, X = [], [], []
for t in np.nonzero((jmax >= jmin) & (kmax >= kmin))[0]:
    jj, kk = np.meshgrid(np.arange(jmin[t], jmax[t] + 1), np.arange(kmin[t], kmax[t] + 1), indexing="ij")
    jj = jj.ravel(); kk = kk.ravel()
    a, b, c = P0[t], P1[t], P2[t]
    det = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])
    if abs(det) < 1e-16: continue
    yy = ys[jj] + 1e-9; zz = zs[kk] + 1.3e-9
    u = ((yy - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (zz - a[2])) / det
    v = ((b[1] - a[1]) * (zz - a[2]) - (yy - a[1]) * (b[2] - a[2])) / det
    ok = (u >= 0) & (v >= 0) & (u + v <= 1)
    if not ok.any(): continue
    J.append(jj[ok]); Kk.append(kk[ok]); X.append(a[0] + u[ok] * (b[0] - a[0]) + v[ok] * (c[0] - a[0]))
J = np.concatenate(J); Kk = np.concatenate(Kk); X = np.concatenate(X)
order = np.lexsort((X, Kk, J)); J, Kk, X = J[order], Kk[order], X[order]
inside = np.zeros(shape, bool)
key = J * shape[2] + Kk
starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]
odd = 0
for s0, s1 in zip(starts[:-1], starts[1:]):
    xs = X[s0:s1]
    if len(xs) % 2: odd += 1; continue
    i = np.round((xs - lo[0]) / h).astype(int)
    for a, b in zip(i[0::2], i[1::2]):
        inside[a:b, J[s0], Kk[s0]] = True
if mode == "cavity":
    # tessuto = dentro la superficie; lume = vuoto racchiuso dal tessuto in almeno 5 delle 6
    # direzioni degli assi (la trachea e' aperta verso l'imboccatura)
    tissue = inside
    hits = np.zeros(shape, np.int8)
    for ax in range(3):
        hits += np.logical_or.accumulate(tissue, axis=ax)
        hits += np.flip(np.logical_or.accumulate(np.flip(tissue, ax), axis=ax), ax)
    lumen = ~tissue & (hits >= 5)
else:
    lumen = inside
print(f"lume: {lumen.sum()} voxel ({lumen.sum()*h**3*1e6:.1f} cm3), colonne dispari {odd}, {time.time()-t0:.0f}s")
dist = ndimage.distance_transform_edt(lumen) * h

free = dist >= r + 0.2e-3                     # il centro della sonda ci sta con 0.2 mm di gioco
lab, n = ndimage.label(free, structure=np.ones((3, 3, 3)))
src = None
for s in np.arange(0.004, 0.03, 0.001):          # primo punto libero sull'asse, dentro l'imboccatura
    g = tuple(np.round((start + axis * s - lo) / h).astype(int))
    if all(0 <= g[i] < shape[i] for i in range(3)) and free[g]:
        src = np.array(g); break
if src is None:
    raise SystemExit("sorgente non libera")
comp = lab == lab[tuple(src)]
idx = -np.ones(shape, np.int64); nodes = np.argwhere(comp); idx[comp] = np.arange(len(nodes))
print(f"voxel liberi raggiungibili: {len(nodes)}")
rows, cols, w = [], [], []
dn = nodes.astype(np.int64)
for d in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1),
          (1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1)]:
    q = dn + d
    ok = (q >= 0).all(1) & (q < shape).all(1)
    q = q[ok]; p = np.nonzero(ok)[0]
    j = idx[q[:, 0], q[:, 1], q[:, 2]]; m = j >= 0
    L = h * np.linalg.norm(d)
    dd = 0.5 * (dist[tuple(dn[p[m]].T)] + dist[tuple(dn[j[m]].T)])
    rows.append(p[m]); cols.append(j[m]); w.append(L * (1 + (2e-3 / dd) ** 2))   # resta sull'asse
G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
               shape=(len(nodes), len(nodes))).tocsr()
s = idx[tuple(src)]
geo, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True)
pos = lo + nodes * h

def path_to(i):
    out = []
    while i >= 0 and i != s:
        out.append(i); i = pred[i]
    return pos[out[::-1]]

paths = []
score = geo.copy()
for k in range(K):
    if paths:
        dmin = cKDTree(np.vstack(paths)).query(pos)[0]
        score = np.where(dmin > 0.02 * (sm.PROBE_RADIUS / 0.0015), geo, -1)
    e = int(np.argmax(score))
    if score[e] <= 0: break
    paths.append(path_to(e))
out = []
for p in paths:
    p = ndimage.uniform_filter1d(p, 9, axis=0, mode="nearest")
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    ss = np.arange(0, seg[-1], 1e-3)
    q = np.column_stack([np.interp(ss, seg, p[:, i]) for i in range(3)])
    lead = q[0] - start
    pre = start + np.outer(np.arange(0, np.linalg.norm(lead), 1e-3), lead / np.linalg.norm(lead))
    q = np.vstack([pre, q])
    out.append(q)
    gi = np.round((q - lo) / h).astype(int)
    clr = dist[tuple(np.clip(gi, 0, shape - 1).T)]
    deep = ((q - start) @ axis) > 0.012
    print(f"percorso {len(out)-1}: lungo {seg[-1]*1000:.0f} mm, "
          f"diametro min del lume {2*clr[deep].min()*1000:.1f} mm, alla fine {2*clr[-1]*1000:.1f} mm")
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"paths_{variant}_{mode}.npz"),
                    lumen=lumen, lo=lo, h=h, dist=dist.astype(np.float32),
                    paths=np.array(out, dtype=object), allow_pickle=True)
print(f"tot {time.time()-t0:.0f}s")
