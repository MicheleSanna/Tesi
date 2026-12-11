"""
Contatto del broncoscopio con le vie aeree descritte dall'albero dei bronchi (albero.json) invece
che da una mesh di triangoli.

IDEA
  Ogni nodo dell'albero (tranne la radice) descrive il tratto di via aerea che lo precede: un
  segmento rettilineo dal nodo padre al nodo, con un raggio (raggio_mm). Le vie aeree sono
  l'unione di queste "capsule" (cilindri con le estremita' arrotondate). La sonda deve restare
  dentro: il centro di ogni sfera di collisione (raggio rho) non puo' allontanarsi dall'asse del
  suo tratto piu' di clear = raggio - rho, cioe' la superficie della sfera non esce dal tubo.

  Niente rilevazione delle collisioni: ogni sfera dello strumento ha dei vincoli unilaterali
  (UnilateralPlaneConstraint di SoftRobots) che tengono il suo centro dalla parte dell'asse di
  alcuni piani. A inizio passo il controller li mette attorno all'asse del tratto della sfera,
  tangenti al cilindro di raggio clear: il primo nel punto piu' vicino alla sfera (sulla retta che
  va dall'asse al centro), gli altri ruotati attorno all'asse (un prisma: con un piano solo la
  sfera potrebbe uscire dalla parte opposta).
  Il vincolo e' risolto dallo stesso solutore dei contatti e dei cavi, e la sua forza compare
  in ContactMonitor come quella dei contatti (ma senza attrito).

  Rispetto ai triangoli:
    - niente spigoli ciechi ne' triangoli a scheggia: la distanza dall'asse e' definita ovunque;
    - il piano c'e' sempre, a qualunque distanza: non esiste una alarmDistance e una punta veloce
      non puo' saltare oltre la parete in un passo (il vincolo vale per tutto il passo);
    - una sfera che per qualche motivo finisce fuori dal tubo viene riportata verso l'asse: non
      esiste "l'altra parte della parete";
    - pochi vincoli per sfera, solo con la sua parete (con dei contatti veri, sfere vicine
      toccherebbero anche le pareti trovate per le altre: alle biforcazioni la stessa sfera finiva
      schiacciata tra pareti di tratti diversi, con forze di decine di N).

  TRATTO DI UNA SFERA: quello in cui la sfera ha piu' margine (clear - distanza dall'asse piu'
  grande). Nelle biforcazioni le capsule si sovrappongono e la scelta passa da un tratto
  all'altro quando la sfera entra nel ramo; il piano del tratto scelto e' prudente (puo' vietare
  un po' di spazio che appartiene a un altro tratto, mai lasciare uscire la sfera).

  APERTURA: il primo tratto (la trachea) e' aperto all'indietro: le sfere prima dell'imboccatura
  (dentro il tubo introduttore) non hanno vincoli (piano lontano).

  BRONCHI PIU' STRETTI DELLA SONDA: raggio < rho darebbe clear < 0 (la sonda non entra). Si usa
  clear = max(raggio - rho, min_clearance): con min_clearance > 0 la sonda puo' seguire l'asse anche
  dei bronchi stretti, come se si dilatassero.

USO (vedi scene_maze.py, AIRWAY_COLLIDER = "tree")
    tree = load_tree(path, scale, place)                         # AirwayTree in metri, nella scena
    planes = add_tree_constraints(root, col_node, scope.col_dofs, n_spheres, park)
    root.addObject(TreeContactController(tree, tree_dofs, scope.col_dofs, planes, clear, park))
"""

from dataclasses import dataclass
import json

import numpy as np
import Sofa.Core


# =============================================================================
# Albero
# =============================================================================
@dataclass
class AirwayTree:
    """Albero dei bronchi come segmenti tra nodi. Lunghezze in metri, coordinate della scena."""

    nodes: np.ndarray        # (N, 3) posizioni dei nodi a riposo
    seg_start: np.ndarray    # (P,) indice del nodo padre di ogni segmento
    seg_end: np.ndarray      # (P,) indice del nodo figlio
    radius: np.ndarray       # (P,) raggio del lume del segmento
    open_start: np.ndarray   # (P,) True per i segmenti aperti all'inizio (la trachea all'imboccatura)
    generation: np.ndarray   # (P,) generazione del segmento (0 = trachea)


def load_tree(path, scale, place, radius_key="raggio_mm"):
    """Legge albero.json (coordinate in mm) e lo porta nella scena: scala 'scale' e poi 'place'
    (la stessa trasformazione applicata alla mesh dei polmoni). Un segmento per ogni nodo con un
    padre; i segmenti che partono dalla radice sono aperti all'inizio."""
    with open(path) as f:
        data = json.load(f)
    nodes = data["nodi"]
    index = {n["id"]: i for i, n in enumerate(nodes)}
    points = place(np.array([n["posizione"] for n in nodes], dtype=float) * scale)
    roots = {n["id"] for n in nodes if n["padre"] is None}
    seg = [n for n in nodes if n["padre"] is not None]
    if any(n.get(radius_key) is None for n in seg):
        raise ValueError(f"{path}: segmenti senza {radius_key!r}")
    return AirwayTree(
        nodes=points,
        seg_start=np.array([index[n["padre"]] for n in seg]),
        seg_end=np.array([index[n["id"]] for n in seg]),
        radius=np.array([n[radius_key] for n in seg], dtype=float) * scale,
        open_start=np.array([n["padre"] in roots for n in seg]),
        generation=np.array([n.get("generazione", 0) for n in seg]))


def inner_wall_triangles(points, tris, tree, sharp_deg=60.0, chunk=4000):
    """Triangoli della superficie INTERNA di una mesh di tubi cavi (parete con faccia interna,
    faccia esterna e anelli di chiusura alle estremita' aperte, normali verso l'esterno della
    parete), riconosciuti con l'albero 'tree' (stesse coordinate di 'points').

    1. La mesh viene divisa in pezzi lungo gli spigoli piu' vivi di sharp_deg: il bordo tra un
       anello di chiusura e le due facce della parete e' a ~90 gradi, quindi nessun pezzo contiene
       sia faccia interna sia faccia esterna.
    2. Ogni pezzo vota (media pesata con l'area) se le sue normali puntano verso l'asse del tratto
       piu' vicino (faccia interna) o lontano da esso (faccia esterna).
    3. Si tiene il pezzo connesso piu' grande tra quelli interni: gli anelli di chiusura, con
       normali lungo l'asse, hanno un voto incerto e restano staccati.
    Serve quando la faccia interna non coincide con i tubi pieni (albero_ATM_001_v2, dove tubi
    cavi e tubi pieni sono stati aggiustati in modo diverso alle giunzioni). Non funziona con
    triangoli a scheggia (normali inaffidabili): con albero_ATM_001 si usano i vertici dei tubi
    pieni. Restituisce gli indici dei triangoli interni."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    points = np.asarray(points, dtype=float)
    tris = np.asarray(tris, dtype=np.int64)
    a, b, c = (points[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(normal, axis=1)
    normal /= np.maximum(2.0 * area[:, None], 1e-30)
    center = (a + b + c) / 3.0

    # voto radiale di ogni triangolo: coseno tra la normale e la direzione asse -> triangolo, con il
    # tratto la cui parete (raggio) e' piu' vicina
    seg_a = tree.nodes[tree.seg_start]
    seg_d = tree.nodes[tree.seg_end] - seg_a
    len2 = np.maximum(np.einsum("pk,pk->p", seg_d, seg_d), 1e-30)
    radial = np.zeros(len(tris))
    for i in range(0, len(tris), chunk):
        q = center[i:i + chunk]
        t = np.clip(np.einsum("spk,pk->sp", q[:, None, :] - seg_a[None], seg_d) / len2, 0.0, 1.0)
        rel = q[:, None, :] - (seg_a[None] + t[..., None] * seg_d[None])
        dist = np.linalg.norm(rel, axis=2)
        j = np.argmin(dist - tree.radius[None, :], axis=1)
        rows = np.arange(len(q))
        radial[i:i + chunk] = (np.einsum("sk,sk->s", normal[i:i + chunk], rel[rows, j])
                               / np.maximum(dist[rows, j], 1e-30))

    # coppie di triangoli adiacenti (stesso spigolo)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    key = edges[:, 0] * len(points) + edges[:, 1]
    face = np.tile(np.arange(len(tris)), 3)
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    f0, f1 = face[order][same], face[order][same + 1]

    def components(link, n):
        graph = coo_matrix((np.ones(len(link[0])), link), shape=(n, n))
        return connected_components(graph, directed=False)[1]

    smooth = np.einsum("ij,ij->i", normal[f0], normal[f1]) > np.cos(np.radians(sharp_deg))
    piece = components((f0[smooth], f1[smooth]), len(tris))
    vote = (np.bincount(piece, weights=area * radial)
            / np.maximum(np.bincount(piece, weights=area), 1e-30))
    inner = vote[piece] < 0.0
    # pezzo connesso piu' grande tra quelli interni
    both = inner[f0] & inner[f1]
    label = components((f0[both], f1[both]), len(tris))
    sizes = np.bincount(label[inner])
    return np.flatnonzero(inner & (label == np.argmax(sizes)))


# =============================================================================
# Geometria: piani di parete
# =============================================================================
def closest_on_segments(points, a, d, len2, open_start):
    """Per ogni punto e ogni segmento [a, a + d]: punto piu' vicino sull'asse e distanza.
    Restituisce (closest (S, P, 3), distanza (S, P), libero (S, P)); libero = il punto sta prima
    dell'inizio di un segmento aperto (fuori dall'imboccatura)."""
    rel = points[:, None, :] - a[None, :, :]
    t = np.einsum("spk,pk->sp", rel, d) / len2[None, :]
    free = open_start[None, :] & (t < 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a[None, :, :] + t[..., None] * d[None, :, :]
    dist = np.linalg.norm(points[:, None, :] - closest, axis=2)
    return closest, dist, free


def margins(points, nodes, tree, clear):
    """Per ogni punto: (margine nel tratto migliore (S,), indice del tratto (S,), punto piu' vicino
    sul suo asse (S, 3)). margine = clear - distanza dall'asse; +inf fuori dall'imboccatura."""
    a = nodes[tree.seg_start]
    d = nodes[tree.seg_end] - a
    len2 = np.maximum(np.einsum("pk,pk->p", d, d), 1e-18)
    closest, dist, free = closest_on_segments(points, a, d, len2, tree.open_start)
    margin = clear[None, :] - dist
    margin[free] = np.inf
    best = margin.argmax(axis=1)
    rows = np.arange(len(points))
    return margin[rows, best], best, closest[rows, best]


def wall_planes(centers, nodes, tree, clear, n_planes=6):
    """Piani di parete per le sfere di centro 'centers' (S, 3), con i nodi dell'albero nelle
    posizioni attuali 'nodes' (N, 3): un prisma di n_planes piani attorno all'asse del tratto della
    sfera, dentro il cilindro di raggio clear. Il primo e' tangente nel punto piu' vicino al
    centro (anche sulle calotte alle estremita' del tratto), gli altri sono ruotati attorno all'asse
    di 360 / n_planes gradi l'uno dall'altro (poligono inscritto): con un piano solo la sfera
    sarebbe libera di uscire dalla parte opposta (nei bronchi stretti la parete opposta e' a pochi
    decimi di mm).

    Restituisce (punti (S, n_planes, 3), normali verso l'asse (S, n_planes, 3), attivi (S,) bool,
    margine (S,)). Non attive (piani da mettere lontano) le sfere fuori dall'imboccatura e quelle
    esattamente sull'asse di una calotta. margine < 0 = superficie della sfera fuori dal tubo."""
    margin, best, axis_pt = margins(centers, nodes, tree, clear)
    d = nodes[tree.seg_end[best]] - nodes[tree.seg_start[best]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    offset = centers - axis_pt
    r = np.linalg.norm(offset, axis=1)
    active = np.isfinite(margin) & (r > 1e-9)
    u = np.zeros_like(offset)
    u[active] = offset[active] / r[active, None]
    # direzione radiale (perpendicolare all'asse): quella di u, o una qualunque se u e' assiale
    radial = offset - np.einsum("sk,sk->s", offset, d)[:, None] * d
    fallback = np.cross(d, np.where(np.abs(d[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]))
    small = np.linalg.norm(radial, axis=1) < 1e-9
    radial[small] = fallback[small]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    side = np.cross(d, radial)
    angles = 2.0 * np.pi * np.arange(n_planes) / n_planes
    out = (np.cos(angles)[None, :, None] * radial[:, None, :]
           + np.sin(angles)[None, :, None] * side[:, None, :])          # (S, n, 3) verso la parete
    out[:, 0] = np.where(active[:, None], u, radial)
    # il primo piano e' tangente al cilindro; gli altri formano un poligono INSCRITTO (vertici sul
    # cilindro): circoscritto, negli angoli la sfera uscirebbe del 15% del gioco con 6 piani
    # (in trachea ~1 mm)
    dist = np.full(n_planes, np.cos(np.pi / n_planes))
    dist[0] = 1.0
    point = axis_pt[:, None, :] + out * (clear[best, None, None] * dist[None, :, None])
    return point, -out, active, margin


def plane_triangles(point, normal):
    """(S, 3, 3) tre punti per ogni piano, nell'ordine di UnilateralPlaneConstraint (SoftRobots):
    (p2 - p1) x (p3 - p1) = normale, di modulo 1. Il modulo conta: il componente usa la normale
    non normalizzata nella matrice dei vincoli e quella normalizzata nella violazione, quindi i
    lati sono lunghi 1 m."""
    helper = np.where(np.abs(normal[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(normal, e1)                 # e1 x e2 = normale
    return np.stack([point, point + e1, point + e2], axis=1)


# =============================================================================
# Vincoli SOFA
# =============================================================================
@dataclass
class TreePlanes:
    """Vincoli dell'albero: n_slots UnilateralPlaneConstraint ("posti") riassegnati a ogni passo
    alle coppie (sfera, piano) che servono.

    I tre punti di ogni posto stanno in un MechanicalObject senza solutore (pareti rigide, non
    spinte dai vincoli), insieme a un punto fisso lontano ("libero"). Il vincolo vuole i quattro
    punti nello stesso MechanicalObject, che quindi e' l'unione (SubsetMultiMapping) dei centri
    delle sfere e di questi punti: [centri (S), punti dei piani (3 n_slots), punto libero]."""

    dofs: object             # punti dei piani (3 per posto) + punto libero, senza solutore
    joint_dofs: object       # centri delle sfere seguiti da tutti i punti di 'dofs'
    constraints: list        # UnilateralPlaneConstraint, uno per posto
    n_spheres: int
    n_planes: int            # piani per sfera
    free_point: np.ndarray   # posizione del punto libero
    n_slots: int             # numero di posti

    def slot_indices(self, slot, sphere):
        """indici (nel MechanicalObject dei vincoli) del posto 'slot' legato alla sfera 'sphere'
        (None = posto libero: il vincolo lega il punto libero, che non e' dello strumento)."""
        k = self.n_spheres + 3 * slot
        first = self.n_spheres + 3 * self.n_slots if sphere is None else int(sphere)
        return [first, k, k + 1, k + 2]


def add_tree_constraints(root, col_node, col_dofs, n_spheres, n_planes=6, n_slots=None,
                         free_point=(0.0, 0.0, 10.0), name="AlberoVincoli"):
    """Vincoli unilaterali (UnilateralPlaneConstraint di SoftRobots, senza attrito) tra le sfere
    dello strumento e i piani di parete (vedi TreePlanes e TreeContactController).

    Perche' i posti: il costo del problema dei vincoli cresce con il quadrato delle righe che
    toccano lo strumento (in prova: 201 righe 35 ms a passo, 603 righe 200 ms, 1206 righe 760 ms),
    e SoftRobots non permette di spegnere un vincolo. Un posto libero lega il punto libero a un
    piano lontano: la sua riga non tocca lo strumento e non costa nulla (e non agisce mai)."""
    n_slots = n_slots or n_spheres * n_planes
    free_point = np.asarray(free_point, dtype=float)
    tri = plane_triangles(np.tile(free_point - [0.0, 0.0, 1.0], (n_slots, 1)),
                          np.tile([0.0, 0.0, 1.0], (n_slots, 1))).reshape(-1, 3)
    points = np.vstack([tri, free_point])
    planes = root.addChild(name + "Piani")
    plane_dofs = planes.addObject("MechanicalObject", name="dofs", template="Vec3d", position=points.tolist())

    node = planes.addChild(name)
    col_node.addChild(node)                  # figlio di entrambi: la mapping ha due ingressi
    centers = np.asarray(col_dofs.position.value, dtype=float)
    pairs = [[0, i] for i in range(n_spheres)] + [[1, j] for j in range(len(points))]
    joint = node.addObject("MechanicalObject", name="dofs", template="Vec3d",
                           position=np.vstack([centers, points]).tolist())
    node.addObject("SubsetMultiMapping", template="Vec3d,Vec3d",
                   input=[col_dofs.getLinkPath(), plane_dofs.getLinkPath()],
                   output="@dofs", indexPairs=np.ravel(pairs).tolist())
    result = TreePlanes(dofs=plane_dofs, joint_dofs=joint, constraints=[], n_spheres=n_spheres,
                        n_planes=n_planes, free_point=free_point, n_slots=n_slots)
    for k in range(n_slots):
        result.constraints.append(node.addObject("UnilateralPlaneConstraint", name=f"parete{k}",
                                                 indices=result.slot_indices(k, None)))
    return result


# =============================================================================
# Controller
# =============================================================================
class TreeContactController(Sofa.Core.Controller):
    """A inizio passo calcola i piani di parete di ogni sfera dello strumento (wall_planes) e
    assegna i posti di vincolo a quelli entro 'reach' dal centro della sfera (le sfere fuori
    dall'imboccatura non ne hanno). Una coppia (sfera, piano) che resta accesa tiene il suo posto.

    tree          AirwayTree (raggi e topologia; le posizioni dei nodi si leggono da tree_dofs)
    tree_dofs     MechanicalObject con le posizioni attuali dei nodi dell'albero (spostato da un
                  MotionController o mappato sul tessuto deformabile); None = nodi fermi
    scope_col     MechanicalObject dei centri delle sfere dello strumento
    planes        TreePlanes (add_tree_constraints)
    clear         (P,) distanza massima consentita tra centro delle sfere e asse di ogni segmento
    reach         piani accesi solo entro questa distanza dal centro della sfera: deve superare lo
                  spostamento massimo di una sfera in un passo. Se i posti non bastano restano
                  accesi i piani piu' vicini (e lo dice una volta)
    Deve stare nella scena DOPO il MotionController che muove tree_dofs (stesso evento, in ordine)."""

    def __init__(self, tree, tree_dofs, scope_col, planes, clear, reach=np.inf, *args, **kwargs):
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.tree = tree
        self.tree_dofs = tree_dofs
        self.scope_col = scope_col
        self.planes = planes
        self.clear = np.asarray(clear, dtype=float)
        self.reach = reach
        self.slot_pair = np.full(planes.n_slots, -1)     # coppia (sfera * n_planes + piano) di ogni posto
        self.n_active = 0             # vincoli accesi nell'ultimo passo
        self.min_margin = np.inf      # margine minimo tra le sfere dentro le vie aeree [m] (< 0 = fuori)
        self.warned = False

    def nodes(self):
        """(N, 3) posizioni attuali dei nodi dell'albero."""
        if self.tree_dofs is None:
            return self.tree.nodes
        return np.asarray(self.tree_dofs.position.value, dtype=float)

    def reset(self):
        """Dopo Sofa.Simulation.reset(): tutti i posti liberi."""
        for k in np.flatnonzero(self.slot_pair >= 0):
            self.planes.constraints[k].indices.value = self.planes.slot_indices(k, None)
        self.slot_pair[:] = -1

    def onAnimateBeginEvent(self, event):
        p = self.planes
        centers = np.asarray(self.scope_col.position.value, dtype=float)
        point, normal, active, margin = wall_planes(centers, self.nodes(), self.tree, self.clear,
                                                    p.n_planes)
        inside = np.isfinite(margin)
        self.min_margin = float(margin[inside].min()) if inside.any() else np.inf

        # coppie (sfera, piano) da accendere: sfere dentro le vie aeree, piani entro 'reach'
        gap = np.einsum("snk,snk->sn", centers[:, None, :] - point, normal).ravel()
        wanted = np.flatnonzero(np.repeat(active, p.n_planes) & (gap < self.reach))
        if len(wanted) > p.n_slots:
            if not self.warned:
                print(f"[albero] servono {len(wanted)} vincoli, i posti sono {p.n_slots}: "
                      "restano accesi i piani piu' vicini (aumenta AIRWAY_TREE_SLOTS)")
                self.warned = True
            wanted = wanted[np.argsort(gap[wanted])[:p.n_slots]]
        # chi resta acceso tiene il posto, i posti liberati vanno alle coppie nuove
        keep = np.isin(self.slot_pair, wanted)
        released = np.flatnonzero(~keep & (self.slot_pair >= 0))
        new = wanted[~np.isin(wanted, self.slot_pair[keep])]
        self.slot_pair[released] = -1
        free = np.flatnonzero(self.slot_pair < 0)
        self.slot_pair[free[:len(new)]] = new
        for k in np.union1d(released, free[:len(new)]):
            pair = self.slot_pair[k]
            p.constraints[k].indices.value = p.slot_indices(k, None if pair < 0 else pair // p.n_planes)
        self.n_active = len(wanted)

        # piani dei posti: quello della coppia, o lontano (sotto il punto libero) se libero
        slot_point = np.tile(p.free_point - [0.0, 0.0, 1.0], (p.n_slots, 1))
        slot_normal = np.tile([0.0, 0.0, 1.0], (p.n_slots, 1))
        used = self.slot_pair >= 0
        slot_point[used] = point.reshape(-1, 3)[self.slot_pair[used]]
        slot_normal[used] = normal.reshape(-1, 3)[self.slot_pair[used]]
        pts = np.vstack([plane_triangles(slot_point, slot_normal).reshape(-1, 3), p.free_point])
        _write(p.dofs.position, pts)
        _write(p.dofs.free_position, pts)
        _write(p.dofs.velocity, np.zeros_like(pts))
        # anche nel MechanicalObject dei vincoli: la mapping lo aggiornerebbe solo durante il
        # passo, e il vincolo legge le posizioni dei piani prima
        s = p.n_spheres
        for data in (p.joint_dofs.position, p.joint_dofs.free_position):
            joint = np.array(data.value, dtype=float)
            if len(joint) == s + len(pts):
                joint[s:] = pts
                _write(data, joint)


def _write(data, values):
    """Scrive un vettore di Vec3 in un Data di SOFA, anche se non e' ancora allocato."""
    if len(data.value) != len(values):
        data.value = values.tolist()
        return
    with data.writeableArray() as array:
        array[:] = values
