"""
Scena semplice: solo navigazione dentro i tubi delle vie aeree (albero dei bronchi della TC
ATM_001), SENZA la mesh dei polmoni, con il broncoscopio a cavi di bronchoscope.py (travi di
BeamAdapter + cavi di SoftRobots), gli stessi comandi, la stessa misura dei contatti e la stessa
telecamera (solo resa procedurale) della scena completa. Analoga alle scene "airways" di
genesis_version e newton_version.

Usa i moduli del progetto cosi' come sono (bronchoscope, controller, contact_monitor,
lung_motion, airway_tree) e legge da scene_maze.py i parametri dello strumento, dei contatti e
della telecamera (senza modificarli): cambiarli li' vale anche per questa scena.

USO
  runSofa -l SofaPython3 -a scene_simple.py
        interfaccia grafica, stessi tasti di scene_maze.py (W/S, A/D, R/F, Q/E, X). La sfera rossa
        e' il goal; la finestra dell'endoscopio si apre come nella scena completa.
  SIMPLE_WEIGHTS=dqn_simple5000.pt SIMPLE_OBS=camera runSofa -l SofaPython3 -a scene_simple.py
        come sopra, ma il broncoscopio lo guida la rete addestrata (osservazione e risoluzione
        come nell'addestramento: SIMPLE_OBS, SIMPLE_CAMERA_RES)
  python scene_simple.py [passi]
        headless: misura i passi al secondo inserendo lo strumento dritto

  RL: python training_loop.py --scene simple [--obs camera] [--goal deepest|random|<id>] ...
      oppure env.MazeEnv(scene="simple", ...) (vedi env.py)

  Variabili d'ambiente (per runSofa, che non passa argomenti alla scena):
      SIMPLE_GOAL=deepest|random|<id nodo>   SIMPLE_BREATHING=1 (pareti che respirano)
      SIMPLE_CAMERA_DEVICE=auto|cuda|cpu (dove si calcolano le immagini dell'endoscopio)
      (parete deformabile, dispositivo del FEM e modello delle vie aeree: DEFORMABLE, SIM_DEVICE e
       AIRWAY_MODEL qui sotto, oppure i parametri di createScene / env.MazeEnv / training_loop.py)
      SIMPLE_WEIGHTS, SIMPLE_OBS=state|camera, SIMPLE_CAMERA_RES=64|96|128 (solo con l'agente)

GOAL E PROGRESSO (AirwayTask, usato da env.py)
  Il goal e' il fondo di un bronco percorribile dalla sonda. Il progresso e' la strada fatta lungo
  l'albero verso il goal: entrare in un ramo sbagliato lo fa diminuire, uscirne lo fa aumentare.
"""

import json
import math
import os
import sys
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation as R
import Sofa.Core

import airway_tree
import bronchoscope
import contact_monitor
import controller
import lung_motion
import scene_maze

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")

# =============================================================================
# CONFIGURAZIONE
# =============================================================================
# Tubi cavi (parete spessa ~1 mm) e albero della stessa TC, in mm (come in scene_maze.py e nelle
# versioni Genesis/Newton). Collide solo la superficie interna (con anche quella esterna, la
# parete piu' sottile della sonda darebbe contatti dalla parte sbagliata).
# Modello delle vie aeree (createScene(airways=...), env.MazeEnv(airways=...), --airways):
#   "tubes" = tubi cavi (AIRWAY_FILE): parete spessa ~1 mm, sostenuta dal tessuto attorno (molle)
#   "block" = blocco di tessuto (cubo) con la cavita' delle vie aeree scavata dentro (BLOCK_DIR):
#             collide la parete della cavita' (BLOCK_CAVITY); deformabile = FEM di tutto il blocco
#             (BLOCK_TETS, i primi nodi sono i vertici della cavita'), con le facce del cubo fisse
AIRWAY_MODEL = "block"
AIRWAY_MODELS = ("tubes", "block")
AIRWAY_FILE = os.path.join("airways", "albero_ATM_001_v2", "tubi_cavi", "tubi.obj")
BLOCK_DIR = os.path.join("airways", "albero_ATM_001_block")
BLOCK_CAVITY = os.path.join(BLOCK_DIR, "cavita.obj")       # normali verso la cavita'
BLOCK_TETS = os.path.join(BLOCK_DIR, "blocco_tetra.vtu")
BLOCK_FACE_TOLERANCE = 1e-3             # [mm] nodi sulle facce del cubo (fissi)
BLOCK_SURFACE = os.path.join(BLOCK_DIR, "blocco.obj")      # superficie del blocco (grafica)
# Grafica delle facce esterne del cubo (solo con "block" e l'interfaccia grafica; non collidono):
# True = visibili, False = si vede solo la parete della cavita'
SHOW_BLOCK_SHELL = True
BLOCK_COLOR = [0.85, 0.75, 0.70, 0.12]  # RGBA delle facce esterne del cubo
TREE_FILE = os.path.join("airways", "albero_ATM_001", "albero.json")
MM = 0.001                              # mm -> m
ANTERIOR = (0.0, -1.0, 0.0)             # davanti del paziente nelle coordinate della TC (LPS)
UP = np.array([0.0, 0.0, 1.0])          # alto della scena (= alto dell'immagine all'inizio)
START_YAW_DEG = 90.0                    # la sonda entra lungo +Y (come scene_maze.py)

PROBE_RADIUS = 0.0015                   # [m] come la scena completa (broncoscopio ultrasottile)
SCOPE_LENGTH = 0.30                     # [m] trachea ~11 cm + bronchi

# Pareti rigide con una piccola cedevolezza di contatto: ogni nodo e' tenuto al suo posto da una
# molla indipendente (come i polmoni rigidi di scene_maze.py, vedi LUNG_WALL_STIFFNESS li').
WALL_STIFFNESS = 2.5e9                  # [Pa/m] pressione per metro di affondamento
WALL_COLOR = [0.85, 0.45, 0.45, 0.35]   # RGBA (semitrasparente)
# Respiro (lung_motion.Breathing): None = pareti ferme
BREATHING = os.environ.get("SIMPLE_BREATHING", "0") not in ("0", "", "false", "no")
BREATHING_AMPLITUDE = 0.03              # [m]
BREATHING_PERIOD = 4.0                  # [s]

# Goal: "deepest" = il fondo raggiungibile piu' lontano dall'imboccatura lungo l'albero (ramo
# percorribile = raggio >= GOAL_MIN_RADIUS_FACTOR * PROBE_RADIUS); "random" = uno a caso a ogni
# episodio dell'RL; un numero = id del nodo in albero.json
GOAL = os.environ.get("SIMPLE_GOAL", "deepest")
GOAL_MIN_RADIUS_FACTOR = 1.15
GOAL_TOLERANCE = 5.0e-3                 # [m] goal raggiunto entro questa distanza lungo il percorso
GOAL_DRAW_RADIUS = PROBE_RADIUS         # [m] sfera rossa del goal (solo grafica)
ESCAPE_MARGIN = 3.0e-3                  # [m] punta oltre la parete di piu' di cosi' = uscita dalle vie aeree

# Parete deformabile (DEFORMABLE, o createScene(deformable=...)): come le versioni
# Genesis/Newton (airway_common.py, airways.py). Tetraedri della parete dei tubi cavi (superficie
# raffinata fino a lati <= TET_REFINE_EDGE, poi tetgen 'pYQ': stessi tetraedri di quelle versioni,
# in cache in assets/airways_cache/), FEM corotazionale, primo tratto della trachea fisso e
# superficie esterna sostenuta dal tessuto attorno (molle SUPPORT_STIFFNESS * area del nodo).
# Collide (e si vede in telecamera) la superficie interna deformata.
DEFORMABLE = True
WALL_YOUNG_MODULUS = 5.0e5              # [Pa] trachea e bronchi principali (con cartilagine)
WALL_POISSON_RATIO = 0.45
WALL_DENSITY = 1000.0                   # [kg/m^3]
SUPPORT_STIFFNESS = 5.0e7               # [N/m^3] tessuto attorno ai bronchi
FIX_MOUTH_LENGTH = 0.01                 # [m] tratto di trachea fisso dall'imboccatura
TET_REFINE_EDGE = 2.5                   # [mm]
TET_SWITCHES = "pYQ"
TET_MIN_QUALITY = 1e-3                  # tetraedri quasi piatti tolti (vedi airways._drop_slivers)
# Solutore del FEM: gradiente coniugato (la correzione dei contatti e' UncoupledConstraintCorrection,
# come scene_maze.py con LINEAR_SOLVER = "iterative"); "cuda" = FEM su GPU con SofaCUDA (CudaVec3f)
FEM_CG_ITERATIONS = 25
SIM_DEVICE = "cuda"
CACHE_DIR = os.path.join(ASSETS, "airways_cache")

CAMERA_RESOLUTIONS = (64, 96, 128)
# Dove si calcolano le immagini dell'endoscopio (raycasting con Warp): "auto" = GPU se c'e',
# "cuda" o "cpu". Con le pareti rigide la simulazione di SOFA e' su CPU (vedi SIM_DEVICE).
CAMERA_DEVICE = os.environ.get("SIMPLE_CAMERA_DEVICE", "auto")


def camera_device():
    choice = str(CAMERA_DEVICE).strip().lower()
    if choice == "auto":
        return None   # EndoscopeCamera sceglie da sola: GPU se disponibile
    if choice in ("cuda", "gpu", "cuda:0"):
        return "cuda:0"
    if choice == "cpu":
        return "cpu"
    raise ValueError(f"CAMERA_DEVICE sconosciuto: {CAMERA_DEVICE!r} (usa auto, cuda o cpu)")


# =============================================================================
# Albero dei bronchi, percorso verso il goal
# =============================================================================
class Tree:
    """albero.json nelle coordinate della scena. Ogni nodo tranne la radice e' la fine di un
    segmento che parte dal padre; radius[i] = raggio del lume di quel segmento."""

    def __init__(self, ids, nodes, parent, radius):
        self.ids, self.nodes, self.parent, self.radius = ids, nodes, parent, radius
        n = len(nodes)
        self.children = [[] for _ in range(n)]
        for i, p in enumerate(parent):
            if p >= 0:
                self.children[p].append(i)
        self.root = int(np.flatnonzero(parent < 0)[0])
        self.seg_end = np.flatnonzero(parent >= 0)
        self.seg_start = parent[self.seg_end]
        self.seg_radius = radius[self.seg_end]
        self.seg_dir = nodes[self.seg_end] - nodes[self.seg_start]
        self.seg_len2 = np.maximum(np.einsum("ij,ij->i", self.seg_dir, self.seg_dir), 1e-30)
        self.seg_length = np.sqrt(self.seg_len2)
        self.seg_open_start = self.seg_start == self.root   # la trachea e' aperta all'imboccatura
        self.dist_root = np.zeros(n)
        for i in self.preorder():
            if parent[i] >= 0:
                self.dist_root[i] = self.dist_root[parent[i]] + np.linalg.norm(nodes[i] - nodes[parent[i]])

    @classmethod
    def load(cls, path):
        """albero.json in mm, coordinate della TC."""
        with open(path) as f:
            data = json.load(f)["nodi"]
        index = {n["id"]: i for i, n in enumerate(data)}
        return cls(np.array([n["id"] for n in data]),
                   np.array([n["posizione"] for n in data], dtype=float),
                   np.array([-1 if n["padre"] is None else index[n["padre"]] for n in data]),
                   np.array([np.nan if n.get("raggio_mm") is None else n["raggio_mm"] for n in data]))

    def transformed(self, place, scale):
        return Tree(self.ids, place(self.nodes), self.parent, self.radius * scale)

    def preorder(self):
        order, stack = [], [self.root]
        while stack:
            i = stack.pop()
            order.append(i)
            stack.extend(self.children[i])
        return order

    def carina(self):
        i = self.root
        while len(self.children[i]) == 1:
            i = self.children[i][0]
        return i

    def path_to(self, node):
        path = [node]
        while self.parent[path[-1]] >= 0:
            path.append(self.parent[path[-1]])
        return path[::-1]

    def index_of(self, node_id):
        hits = np.flatnonzero(self.ids == int(node_id))
        if not len(hits):
            raise ValueError(f"nodo {node_id} non presente in albero.json")
        return int(hits[0])

    def reachable_ends(self, min_radius):
        """Fondi dei percorsi con lume di raggio >= min_radius, dal piu' lontano lungo l'albero."""
        ends, stack = [], [self.root]
        while stack:
            i = stack.pop()
            ok = [c for c in self.children[i] if self.radius[c] >= min_radius]
            if ok:
                stack.extend(ok)
            elif i != self.root:
                ends.append(i)
        return sorted(ends, key=lambda i: -self.dist_root[i])

    def locate(self, point):
        """Segmento con la parete piu' vicina (distanza dall'asse - raggio) al punto: (segmento,
        parametro t lungo il segmento, distanza dall'asse)."""
        a = self.nodes[self.seg_start]
        t = ((point - a) * self.seg_dir).sum(axis=1) / self.seg_len2
        t = np.where(self.seg_open_start, np.minimum(t, 1.0), np.clip(t, 0.0, 1.0))
        dist = np.linalg.norm(point - (a + t[:, None] * self.seg_dir), axis=1)
        j = int(np.argmin(dist - self.seg_radius))
        return j, float(t[j]), float(dist[j])


class Route:
    """Percorso imboccatura -> goal lungo l'albero. progress(p) = distanza percorsa lungo l'albero
    [m]; in un ramo sbagliato che si stacca dal percorso nel nodo a vale d(a) - (strada fatta nel
    ramo sbagliato)."""

    def __init__(self, tree, goal):
        self.tree, self.goal = tree, int(goal)
        self.path = tree.path_to(self.goal)
        self.on_path = np.zeros(len(tree.nodes), dtype=bool)
        self.on_path[self.path] = True
        self.anchor = np.zeros(len(tree.nodes), dtype=int)   # antenato piu' vicino sul percorso
        for i in tree.preorder():
            self.anchor[i] = i if self.on_path[i] else self.anchor[tree.parent[i]]
        self.length = float(tree.dist_root[self.goal])
        self.goal_point = tree.nodes[self.goal].copy()

    def progress(self, point):
        """(progresso [m], True se la punta e' nel ramo giusto)."""
        tree = self.tree
        j, t, _ = tree.locate(np.asarray(point, dtype=float))
        arc = tree.dist_root[tree.seg_start[j]] + t * tree.seg_length[j]
        end = tree.seg_end[j]
        if self.on_path[end]:
            return arc, True
        return 2.0 * tree.dist_root[self.anchor[end]] - arc, False


class AirwayTask(Sofa.Core.Controller):
    """Goal e progresso lungo l'albero (lo trova env.py con root.getObject("AirwayTask")). Con la
    grafica scrive a schermo il progresso a ogni passo."""

    def __init__(self, tree, goal, probe_ctrl, axis, label=None, *args, **kwargs):
        """goal: "deepest", "random" o id di albero.json (vedi GOAL)."""
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.tree, self.probe_ctrl, self.label = tree, probe_ctrl, label
        self.axis = np.asarray(axis, dtype=float)
        self.goal_setting = str(goal)
        self.candidates = tree.reachable_ends(GOAL_MIN_RADIUS_FACTOR * PROBE_RADIUS)
        self.route = None
        self.new_episode(np.random.default_rng(0))

    def new_episode(self, rng):
        """Goal dell'episodio: cambia solo con "random" (rng = generatore di numeri casuali)."""
        if self.goal_setting == "deepest":
            goal = self.candidates[0]
        elif self.goal_setting == "random":
            goal = int(self.candidates[rng.integers(len(self.candidates))])
        else:
            goal = self.tree.index_of(int(self.goal_setting))
        if self.route is None or self.route.goal != goal:
            self.route = Route(self.tree, goal)

    @property
    def goal_point(self):
        return self.route.goal_point

    @property
    def goal_id(self):
        return int(self.tree.ids[self.route.goal])

    def progress(self, point):
        """(progresso lungo il percorso [m], True se nel ramo giusto)."""
        return self.route.progress(point)

    def reached(self, s, on_route):
        return bool(on_route and self.route.length - s < GOAL_TOLERANCE)

    def escaped(self, point):
        """La punta e' uscita dalle vie aeree (oltre la parete di ESCAPE_MARGIN) dopo l'imboccatura."""
        if np.asarray(point) @ self.axis < 0.0:
            return False
        j, _, dist = self.tree.locate(np.asarray(point, dtype=float))
        return bool(dist > self.tree.seg_radius[j] + ESCAPE_MARGIN)

    def onAnimateEndEvent(self, event):
        if self.label is None:
            return
        pose = self.probe_ctrl.get_tip_pose()
        if np.all(np.isfinite(pose)):
            s, ok = self.progress(pose[0:3])
            self.label.label.value = (f"percorso verso il goal: {s * 1000:6.1f} / {self.route.length * 1000:.0f} mm"
                                      f"{'' if ok else '  (ramo sbagliato)'}")


# =============================================================================
# Geometria
# =============================================================================
def frame_rotation(axis, anterior, target_axis, target_up):
    """Rotazione che porta axis su target_axis e la parte di anterior perpendicolare all'asse su
    target_up."""
    def frame(a, u):
        a = np.asarray(a, dtype=float) / np.linalg.norm(a)
        u = np.asarray(u, dtype=float) - (np.asarray(u, dtype=float) @ a) * a
        u /= np.linalg.norm(u)
        return np.column_stack([a, u, np.cross(a, u)])
    return R.from_matrix(frame(target_axis, target_up) @ frame(axis, anterior).T)


def placement(tree_mm, points_mm, insertion_axis):
    """Trasformazione coordinate della TC [mm] -> scena [m], senza la mesh dei polmoni (che in
    scene_maze.py da' l'asse della trachea): l'asse radice -> carena dell'albero va lungo
    insertion_axis, ANTERIOR verso UP, e l'imboccatura (primo vertice della trachea che si
    incontra entrando) nell'origine. Restituisce place(p_mm) -> p_m."""
    root = tree_mm.nodes[tree_mm.root]
    axis = tree_mm.nodes[tree_mm.carina()] - root
    rotation = frame_rotation(axis, ANTERIOR, insertion_axis, UP)
    p = rotation.apply((points_mm - root) * MM)
    axial = p @ insertion_axis
    radial = np.linalg.norm(p - axial[:, None] * insertion_axis, axis=1)
    trachea_radius = float(np.nanmax(tree_mm.radius[tree_mm.children[tree_mm.root]])) * MM
    near = (radial < 1.5 * trachea_radius) & (axial < 0.5 * np.linalg.norm(axis) * MM)
    mouth = float(axial[near].min()) if near.any() else 0.0
    return lambda q_mm: rotation.apply((np.asarray(q_mm, dtype=float) - root) * MM) - mouth * insertion_axis


def _read_tubes():
    """Tubi cavi [mm]: punti, triangoli e maschera della superficie interna; albero [mm]."""
    import meshio
    tree_path = os.path.join(ASSETS, TREE_FILE)
    surface = meshio.read(os.path.join(ASSETS, AIRWAY_FILE))
    points_mm = np.asarray(surface.points, dtype=float)
    tris = np.asarray(surface.cells_dict["triangle"], dtype=np.int64)
    inner = np.zeros(len(tris), dtype=bool)
    inner[airway_tree.inner_wall_triangles(points_mm, tris,
                                           airway_tree.load_tree(tree_path, 1.0, lambda p: p))] = True
    return points_mm, tris, inner, Tree.load(tree_path)


def _read_block_cavity():
    """Parete della cavita' del blocco [mm] (tutti i triangoli collidono) e albero [mm]."""
    import meshio
    surface = meshio.read(os.path.join(ASSETS, BLOCK_CAVITY))
    return (np.asarray(surface.points, dtype=float), np.asarray(surface.cells_dict["triangle"], dtype=np.int64),
            Tree.load(os.path.join(ASSETS, TREE_FILE)))


def add_block_shell(root, insertion_axis, wall_points, cavity_tris, wall_dofs=None):
    """Grafica delle facce esterne del blocco (BLOCK_SURFACE senza la parete della cavita'), che
    altrimenti non si vedrebbe: si vede solo la cavita', con la stessa forma dei tubi. Con la parete
    deformabile (wall_dofs) segue i nodi del FEM; altrimenti e' ferma. Non collide."""
    import meshio
    from scipy.spatial import cKDTree
    cavity_mm, _, tree_mm = _read_block_cavity()
    place = placement(tree_mm, cavity_mm, insertion_axis)
    surface = meshio.read(os.path.join(ASSETS, BLOCK_SURFACE))
    verts = place(np.asarray(surface.points, dtype=float))
    tris = np.asarray(surface.cells_dict["triangle"], dtype=np.int64)
    dist, idx = cKDTree(wall_points).query(verts)
    node = np.where(dist < 1e-6, idx, -1)            # vertice -> nodo della parete (-1 = nessuno)
    cavity = {tuple(t) for t in np.sort(cavity_tris, axis=1)}
    mapped = np.sort(node[tris], axis=1)
    outer = np.array([tuple(t) not in cavity for t in mapped])
    shell = root.addChild("Blocco")
    if wall_dofs is not None:
        if (node[np.unique(tris[outer])] < 0).any():
            raise RuntimeError(f"{BLOCK_SURFACE}: vertici che non sono nodi di {BLOCK_TETS}")
        shell.addObject("OglModel", name="ogl", position=wall_points.tolist(),
                        triangles=node[tris[outer]].tolist(), color=BLOCK_COLOR)
        shell.addObject("IdentityMapping", input=wall_dofs.getLinkPath(), output="@ogl")
    else:
        shell.addObject("OglModel", name="ogl", position=verts.tolist(), triangles=tris[outer].tolist(),
                        color=BLOCK_COLOR)
    print(f"  grafica del blocco: {int(outer.sum())} triangoli delle facce esterne")


def check_model(model):
    model = AIRWAY_MODEL if model is None else str(model)
    if model not in AIRWAY_MODELS:
        raise ValueError(f"modello delle vie aeree sconosciuto: {model!r} (usa {', '.join(AIRWAY_MODELS)})")
    return model


def load_geometry(insertion_axis, model=None):
    """Superficie interna dei tubi (punti [m], triangoli) e albero, nelle coordinate della scena.
    La superficie interna si riconosce con l'albero (airway_tree.inner_wall_triangles)."""
    if check_model(model) == "block":
        points_mm, tris, tree_mm = _read_block_cavity()
        place = placement(tree_mm, points_mm, insertion_axis)
        print(f"  vie aeree: {BLOCK_CAVITY}, {len(points_mm)} nodi, {len(tris)} triangoli (parete della cavita')")
        return place(points_mm), tris, tree_mm.transformed(place, MM)
    points_mm, tris, inner, tree_mm = _read_tubes()
    n_all = len(tris)
    used, tris = np.unique(tris[inner], return_inverse=True)
    tris = tris.reshape(-1, 3)
    place = placement(tree_mm, points_mm[used], insertion_axis)
    print(f"  vie aeree: {AIRWAY_FILE}, {len(used)} nodi, {len(tris)} triangoli (superficie interna, su {n_all})")
    return place(points_mm[used]), tris, tree_mm.transformed(place, MM)


def add_walls(root, points, tris, info, with_visual):
    """Pareti: superficie di triangoli i cui nodi sono tenuti al loro posto (o, con BREATHING, al
    movimento del respiro) da molle indipendenti di rigidezza WALL_STIFFNESS * area del nodo.
    Stessa costruzione dei polmoni rigidi di scene_maze.py: con nodi indipendenti la correzione
    UncoupledConstraintCorrection e' esatta. Restituisce il MechanicalObject (per la telecamera)."""
    dt = root.dt.value
    node = root.addChild("VieAeree")
    # sistema diagonale: il gradiente coniugato converge in pochissime iterazioni
    node.addObject("EulerImplicitSolver", rayleighStiffness=0.1, rayleighMass=0.1)
    node.addObject("CGLinearSolver", iterations=10, tolerance=1e-12, threshold=1e-15)
    node.addObject("MeshTopology", name="topo", position=points.tolist(), triangles=tris.tolist())
    dofs = node.addObject("MechanicalObject", name="dofs", template="Vec3d", position=points.tolist())
    a, b, c = (points[tris[:, i]] for i in range(3))
    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    node_area = np.zeros(len(points))
    for i in range(3):
        np.add.at(node_area, tris[:, i], tri_area / 3.0)
    stiffness = WALL_STIFFNESS * np.maximum(node_area, 1e-12)
    # massa piccola: risposta quasi statica, serve solo a rendere il sistema invertibile
    node.addObject("DiagonalMass", name="massa", vertexMass=(1e-3 * stiffness * dt ** 2).tolist())
    if BREATHING:
        rest = root.addChild("RiposoVieAeree")
        rest_dofs = rest.addObject("MechanicalObject", name="dofs", template="Vec3d", position=points.tolist())
        node.addObject("RestShapeSpringsForceField", name="pareti", stiffness=stiffness.tolist(),
                       external_rest_shape="@../RiposoVieAeree/dofs")
        root.addObject(lung_motion.MotionController(
            lung_motion.Breathing(points, info, amplitude=BREATHING_AMPLITUDE, period=BREATHING_PERIOD),
            rest_dofs, name="MotionVieAeree"))
    else:
        node.addObject("RestShapeSpringsForceField", name="pareti", stiffness=stiffness.tolist())
    node.addObject("UncoupledConstraintCorrection", compliance=(1.0 / stiffness).tolist())
    node.addObject("TriangleCollisionModel")
    if scene_maze.WALL_CONTACT == "lmd":
        node.addObject("LineCollisionModel")
        node.addObject("PointCollisionModel")
    if with_visual:
        vis = node.addChild("Visuale")
        vis.addObject("OglModel", name="ogl", position=points.tolist(), triangles=tris.tolist(), color=WALL_COLOR)
        vis.addObject("IdentityMapping", input="@../dofs", output="@ogl")
    print(f"  pareti: cedevolezza di contatto {WALL_STIFFNESS:g} Pa/m, {'respiro' if BREATHING else 'ferme'}")
    return dofs


# =============================================================================
# Parete deformabile
# =============================================================================
def _refine_surface(points, tris, max_edge, labels, max_passes=30):
    """Bisezione del lato piu' lungo finche' nessun lato supera max_edge (stesso algoritmo di
    refine_surface in genesis_version/airways.py: stessa mesh). labels ereditate dai figli."""
    points = np.asarray(points, dtype=float)
    tris = np.asarray(tris, dtype=np.int64)
    labels = np.asarray(labels)
    for _ in range(max_passes):
        ea, eb = tris[:, [1, 2, 0]], tris[:, [2, 0, 1]]
        key = np.minimum(ea, eb) * len(points) + np.maximum(ea, eb)
        uniq, eid = np.unique(key, return_inverse=True)
        eid = eid.reshape(-1, 3)
        length = np.linalg.norm(points[ea] - points[eb], axis=2)
        longest = np.argmax(length, axis=1)
        rows = np.arange(len(tris))
        marked = np.zeros(len(uniq), dtype=bool)
        too_long = length[rows, longest] > max_edge
        marked[eid[rows[too_long], longest[too_long]]] = True
        if not marked.any():
            break
        while True:            # mesh conforme: chi ha un lato diviso divide anche il suo lato piu' lungo
            add = marked[eid].any(axis=1) & ~marked[eid[rows, longest]]
            if not add.any():
                break
            marked[eid[rows[add], longest[add]]] = True
        mid_id = -np.ones(len(uniq), dtype=np.int64)
        idx = np.flatnonzero(marked)
        mid_id[idx] = len(points) + np.arange(len(idx))
        a_e, b_e = uniq[idx] // len(points), uniq[idx] % len(points)
        points = np.vstack([points, 0.5 * (points[a_e] + points[b_e])])
        r = longest
        a, b, c = tris[rows, r], tris[rows, (r + 1) % 3], tris[rows, (r + 2) % 3]
        m = mid_id[eid[rows, r]]
        n1, n2 = mid_id[eid[rows, (r + 1) % 3]], mid_id[eid[rows, (r + 2) % 3]]
        out, lab = [], []

        def emit(sel, *corners):
            out.append(np.stack([x[sel] for x in corners], axis=1))
            lab.append(labels[sel])

        none = m < 0
        emit(none, a, b, c)
        has1, has2 = (n1 >= 0) & ~none, (n2 >= 0) & ~none
        emit(~none & ~has2, a, b, m)
        emit(has2, a, n2, m)
        emit(has2, n2, b, m)
        emit(~none & ~has1, a, m, c)
        emit(has1, a, m, n1)
        emit(has1, n1, m, c)
        tris, labels = np.concatenate(out), np.concatenate(lab)
    return points, tris, labels


def _tet_quality(points, tets):
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    vol = np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0
    edges = np.stack([np.linalg.norm(x - y, axis=1) for x, y in
                      ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))], axis=1)
    return vol / (edges.max(axis=1) ** 3 / (6.0 * np.sqrt(2.0)))


def load_block_tets(insertion_axis):
    """Blocco in tetraedri (BLOCK_TETS): stessi valori restituiti da load_wall_tets, senza nodi
    sostenuti da molle; i nodi sulle facce del cubo sono in 'fixed'."""
    import meshio
    points_mm, cavity, tree_mm = _read_block_cavity()
    mesh = meshio.read(os.path.join(ASSETS, BLOCK_TETS))
    nodes_mm = np.asarray(mesh.points, dtype=float)
    tets = np.asarray(mesh.cells_dict["tetra"], dtype=np.int64)
    if len(nodes_mm) < len(points_mm) or not np.allclose(nodes_mm[:len(points_mm)], points_mm, atol=1e-5):
        raise RuntimeError(f"{BLOCK_TETS}: i primi nodi non sono i vertici di {BLOCK_CAVITY}")
    place = placement(tree_mm, points_mm, insertion_axis)
    lo, hi = nodes_mm.min(axis=0), nodes_mm.max(axis=0)
    on_face = ((np.abs(nodes_mm - lo) < BLOCK_FACE_TOLERANCE) | (np.abs(nodes_mm - hi) < BLOCK_FACE_TOLERANCE)).any(axis=1)
    points = place(nodes_mm)
    bad = _tet_quality(points, tets) < TET_MIN_QUALITY
    count = np.bincount(tets[~bad].ravel(), minlength=len(points))
    bad &= ~(count[tets] == 0).any(axis=1)
    tets = tets[~bad]
    print(f"  blocco deformabile: {BLOCK_TETS}, {len(points)} nodi, {len(tets)} tetraedri "
          f"({int(bad.sum())} degeneri tolti), {len(cavity)} triangoli della cavita', "
          f"{int(on_face.sum())} nodi sulle facce del cubo (fissi)")
    return (points, tets, cavity, np.zeros(0, dtype=np.int64), np.zeros(0), tree_mm.transformed(place, MM),
            np.flatnonzero(on_face))


def load_wall_tets(insertion_axis):
    """Parete dei tubi in tetraedri, nelle coordinate della scena (stessa trasformazione di
    load_geometry). Restituisce (punti [m], tetraedri, triangoli interni, nodi esterni, area
    esterna di ogni nodo esterno [m^2], albero)."""
    import hashlib
    points_mm, tris, inner, tree_mm = _read_tubes()
    place = placement(tree_mm, points_mm[np.unique(tris[inner])], insertion_axis)
    st = os.stat(os.path.join(ASSETS, AIRWAY_FILE))
    key = hashlib.sha1(f"{AIRWAY_FILE}:{st.st_size}:{TET_REFINE_EDGE}:{TET_SWITCHES}".encode()).hexdigest()[:12]
    cache = os.path.join(CACHE_DIR, f"tubi_tets_{key}.npz")
    if os.path.exists(cache):
        data = np.load(cache)
        nodes_mm, tets, ref_tris, ref_inner = (data[k] for k in ("nodes", "tets", "tris", "inner"))
    else:
        import tetgen
        print(f"  parete: raffino la superficie (lati <= {TET_REFINE_EDGE:g} mm) e creo i tetraedri "
              f"con tetgen ({TET_SWITCHES}), una volta sola...")
        ref_mm, ref_tris, ref_inner = _refine_surface(points_mm, tris, TET_REFINE_EDGE, inner)
        nodes_mm, tets = tetgen.TetGen(ref_mm, ref_tris).tetrahedralize(switches=TET_SWITCHES)[:2]
        tets = np.asarray(tets, dtype=np.int64)
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez(cache, nodes=nodes_mm, tets=tets, tris=ref_tris, inner=ref_inner)
    points = place(nodes_mm)
    bad = _tet_quality(points, tets) < TET_MIN_QUALITY      # come airways._drop_slivers
    count = np.bincount(tets[~bad].ravel(), minlength=len(points))
    bad &= ~(count[tets] == 0).any(axis=1)
    tets = tets[~bad]
    inner_tris = ref_tris[ref_inner.astype(bool)]
    surface = np.zeros(len(points), dtype=bool)
    surface[ref_tris.ravel()] = True
    on_inner = np.zeros(len(points), dtype=bool)
    on_inner[inner_tris.ravel()] = True
    outer_nodes = np.flatnonzero(surface & ~on_inner)
    a, b, c = (points[ref_tris[:, i]] for i in range(3))
    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    node_area = np.zeros(len(points))
    for i in range(3):
        np.add.at(node_area, ref_tris[:, i], tri_area / 3.0)
    print(f"  parete deformabile: {len(points)} nodi, {len(tets)} tetraedri ({int(bad.sum())} degeneri tolti), "
          f"{len(inner_tris)} triangoli interni")
    return (points, tets, inner_tris, outer_nodes, node_area[outer_nodes], tree_mm.transformed(place, MM),
            np.zeros(0, dtype=np.int64))


def sim_on_cuda():
    choice = str(SIM_DEVICE).strip().lower()
    if choice == "cpu":
        return False
    if choice not in ("cuda", "gpu", "cuda:0"):
        raise ValueError(f"SIM_DEVICE sconosciuto: {SIM_DEVICE!r} (usa cpu o cuda)")
    import SofaRuntime
    if not SofaRuntime.importPlugin("SofaCUDA.Component"):
        raise RuntimeError("SIM_DEVICE = cuda ma il plugin SofaCUDA non e' disponibile")
    return True


def add_deformable_walls(root, points, tets, inner_tris, outer_nodes, outer_area, axis, with_visual,
                         fixed_nodes=()):
    """Parete FEM (vedi DEFORMABLE). Restituisce il MechanicalObject Vec3d dei nodi (per la telecamera)."""
    import mesh_utilities
    use_cuda = sim_on_cuda()
    node = root.addChild("VieAeree")
    node.addObject("EulerImplicitSolver", rayleighStiffness=0.1, rayleighMass=0.1)
    node.addObject("CGLinearSolver", iterations=FEM_CG_ITERATIONS,
                   tolerance=scene_maze.CUDA_CG_TOLERANCE if use_cuda else 1e-9, threshold=1e-12)
    node.addObject("TetrahedronSetTopologyContainer", name="topo", position=points.tolist(),
                   tetrahedra=tets.tolist())
    dofs = node.addObject("MechanicalObject", name="dofs", template="CudaVec3f" if use_cuda else "Vec3d",
                          position=points.tolist())
    node.addObject("UniformMass", totalMass=WALL_DENSITY * mesh_utilities.total_volume(points, tets))
    node.addObject("TetrahedronFEMForceField", method="large", youngModulus=WALL_YOUNG_MODULUS,
                   poissonRatio=WALL_POISSON_RATIO)
    fixed = np.union1d(np.flatnonzero(points @ axis < FIX_MOUTH_LENGTH), np.asarray(fixed_nodes, dtype=np.int64))
    node.addObject("FixedProjectiveConstraint", indices=fixed.tolist())
    node.addObject("UncoupledConstraintCorrection",
                   defaultCompliance=1.0 / (WALL_YOUNG_MODULUS * mesh_utilities.mean_edge_length(points, tets)))
    # nodi su CPU (Vec3d): con CUDA una copia, collegata alla GPU dalla mapping (molle, collisioni)
    cpu = node
    if use_cuda:
        cpu = node.addChild("CopiaCPU")
        cpu.addObject("MechanicalObject", name="dofs", template="Vec3d")
        cpu.addObject("IdentityMapping", input="@../dofs", output="@dofs")
    if len(outer_nodes):        # tessuto attorno ai tubi (il blocco non ne ha: facce del cubo fisse)
        support = cpu.addChild("Sostegno")
        support.addObject("MechanicalObject", name="dofs", template="Vec3d", position=points[outer_nodes].tolist())
        support.addObject("RestShapeSpringsForceField",
                          stiffness=(SUPPORT_STIFFNESS * np.maximum(outer_area, 1e-12)).tolist())
        support.addObject("SubsetMapping", input="@../dofs", output="@dofs", indices=outer_nodes.tolist())
    surf = cpu.addChild("Superficie")
    surf.addObject("TriangleSetTopologyContainer", name="topo", triangles=inner_tris.tolist())
    surf.addObject("TriangleCollisionModel")
    if scene_maze.WALL_CONTACT == "lmd":
        surf.addObject("LineCollisionModel")
        surf.addObject("PointCollisionModel")
    if with_visual:
        vis = surf.addChild("Visuale")
        vis.addObject("OglModel", name="ogl", position=points.tolist(), triangles=inner_tris.tolist(),
                      color=WALL_COLOR)
        vis.addObject("IdentityMapping", input="@../../dofs", output="@ogl")
    print(f"  pareti deformabili: FEM su {'GPU (SofaCUDA)' if use_cuda else 'CPU'}, E {WALL_YOUNG_MODULUS:g} Pa, "
          f"{len(fixed)} nodi fissi, {len(outer_nodes)} nodi esterni sostenuti ({SUPPORT_STIFFNESS:g} N/m^3)")
    return cpu.getObject("dofs")


# =============================================================================
# Scena
# =============================================================================
PLUGINS = [
    "Sofa.Component.AnimationLoop",
    "Sofa.Component.Collision.Detection.Algorithm",
    "Sofa.Component.Collision.Detection.Intersection",
    "Sofa.Component.Collision.Geometry",
    "Sofa.Component.Collision.Response.Contact",
    "Sofa.Component.Constraint.Lagrangian.Correction",
    "Sofa.Component.Constraint.Lagrangian.Solver",
    "Sofa.Component.Constraint.Projective",
    "Sofa.Component.LinearSolver.Direct",
    "Sofa.Component.LinearSolver.Iterative",
    "Sofa.Component.Mapping.Linear",
    "Sofa.Component.Mapping.NonLinear",
    "Sofa.Component.Mass",
    "Sofa.Component.MechanicalLoad",
    "Sofa.Component.ODESolver.Backward",
    "Sofa.Component.SolidMechanics.FEM.Elastic",
    "Sofa.Component.SolidMechanics.Spring",
    "Sofa.Component.StateContainer",
    "Sofa.Component.Topology.Container.Constant",
    "Sofa.Component.Topology.Container.Dynamic",
    "Sofa.Component.Topology.Mapping",
    "Sofa.Metis",
    "BeamAdapter",      # travi dello strumento
    "SoftRobots",       # cavi tendinei
]


def createScene(root, with_visual=True, with_camera=None, goal=None, camera_resolution=None, deformable=None,
                airways=None):
    """Costruisce la scena (punto d'ingresso di runSofa e di env.py).

    with_camera: True / False = con / senza telecamera; None = come scene_maze.CAMERA_ENABLED con
    la grafica. goal: "deepest", "random" o id di albero.json (None = GOAL). camera_resolution:
    lato dell'immagine dell'agente [px] (None = scene_maze.CAMERA_RESOLUTION). deformable: parete
    FEM (None = DEFORMABLE). airways: "tubes" o "block" (None = AIRWAY_MODEL).
    Con la variabile d'ambiente SIMPLE_WEIGHTS il broncoscopio lo guida la rete addestrata."""
    sm = scene_maze
    weights = os.environ.get("SIMPLE_WEIGHTS")
    agent_obs = os.environ.get("SIMPLE_OBS", "state")
    if weights and agent_obs == "camera":
        with_camera = True
        camera_resolution = camera_resolution or int(os.environ.get("SIMPLE_CAMERA_RES", sm.CAMERA_RESOLUTION))
    if with_camera is None:
        with_camera = sm.CAMERA_ENABLED and with_visual
    camera_resolution = int(camera_resolution or sm.CAMERA_RESOLUTION)
    if camera_resolution not in CAMERA_RESOLUTIONS:
        raise ValueError(f"risoluzione {camera_resolution} non prevista (usa {CAMERA_RESOLUTIONS})")

    radius = PROBE_RADIUS
    q0 = R.from_rotvec(UP * math.radians(START_YAW_DEG)).as_quat()
    axis = R.from_quat(q0).apply([1.0, 0.0, 0.0])
    deformable = DEFORMABLE if deformable is None else bool(deformable)
    airways = check_model(airways)
    if deformable:
        load = load_block_tets if airways == "block" else load_wall_tets
        wall_points, tets, tris, outer_nodes, outer_area, tree, fixed_nodes = load(axis)
        points = wall_points[np.unique(tris)]        # superficie interna a riposo
    else:
        points, tris, tree = load_geometry(axis, airways)
        wall_points = points
    start = -axis * 2.0 * radius                    # punta appena fuori dall'imboccatura
    step_scale = sm.DT / sm.DT_REF
    trans_step = (sm.TRANSLATION_STEP or 0.5 * radius) * step_scale
    rot_step = math.radians(sm.ROTATION_STEP_DEG) * step_scale
    bend_step = sm.BEND_STEP * step_scale
    diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    print(f"=== Scena semplice: vie aeree '{airways}' {'deformabili' if deformable else 'rigide'}; albero {len(tree.nodes)} nodi, carena a "
          f"{tree.dist_root[tree.carina()] * 1000:.0f} mm; punta all'inizio {np.round(start * 1000, 2)} mm, "
          f"avanzamento {trans_step * 1000:.3f} mm/passo, dt {sm.DT * 1000:g} ms ===")

    root.addObject("RequiredPlugin", name="plugins", pluginName=PLUGINS + (
        ["CollisionOBBCapsule"] if sm.SCOPE_COLLIDER == "capsules" else []) + (
        ["Sofa.Component.Visual", "Sofa.Component.IO.Mesh", "Sofa.GL.Component.Rendering2D",
         "Sofa.GL.Component.Rendering3D"] if with_visual else []))
    labels = []
    if with_visual:
        root.addObject("VisualStyle", displayFlags="showVisualModels")
        for i in range(6):   # 4 righe strumento + 1 contatti + 1 percorso
            labels.append(root.addObject("OglLabel", name=f"poseLabel{i}", label="", x=10, y=10 + 22 * i,
                                         fontsize=14, selectContrastingColor=True))
    root.dt = sm.DT
    root.gravity = [0.0, 0.0, 0.0]

    # --- loop e contatti (stesse impostazioni di scene_maze.py) -------------------------------
    root.addObject("FreeMotionAnimationLoop")
    constraint_solver = root.addObject(sm.CONSTRAINT_SOLVER + "ConstraintSolver", name="constraintSolver",
                                       maxIterations=sm.CONSTRAINT_ITERATIONS,
                                       tolerance=sm.CONSTRAINT_TOLERANCE, computeConstraintForces=True)
    root.addObject("CollisionPipeline")
    root.addObject("BruteForceBroadPhase")
    root.addObject("BVHNarrowPhase")
    if sm.SCOPE_COLLIDER == "capsules":
        intersection = "NewProximityIntersection"
    elif sm.WALL_CONTACT == "lmd":
        intersection = "LocalMinDistance"
    else:
        intersection = "MinProximityIntersection"
    root.addObject(intersection, alarmDistance=sm.ALARM_DISTANCE_RATIO * radius,
                   contactDistance=sm.CONTACT_DISTANCE_RATIO * radius)
    root.addObject("CollisionResponse", response="FrictionContactConstraint",
                   responseParams=f"mu={sm.FRICTION}")

    # --- pareti ----------------------------------------------------------------------------
    info = lung_motion.SceneInfo(mouth=np.asarray(start, dtype=float), axis=axis, up=UP)
    if deformable:
        wall_dofs = add_deformable_walls(root, wall_points, tets, tris, outer_nodes, outer_area, axis,
                                         with_visual, fixed_nodes=fixed_nodes)
    else:
        wall_dofs = add_walls(root, points, tris, info, with_visual)
    if with_visual and airways == "block" and SHOW_BLOCK_SHELL:
        add_block_shell(root, axis, wall_points, tris, wall_dofs if deformable else None)

    # --- broncoscopio, comandi, contatti (moduli del progetto) -------------------------------
    params = replace(sm.scope_params(radius), length=SCOPE_LENGTH)
    tube_end = bronchoscope.introducer_end_for_mesh(points, start, axis, sm.INTRODUCER_GAP)
    scope = bronchoscope.add_bronchoscope(root, start, q0, params, with_visual=with_visual,
                                          introducer_end=tube_end)
    keyboard = sm.create_keyboard() if with_visual else None
    probe_ctrl = root.addObject(controller.BronchoscopeController(
        scope, UP, trans_step, rot_step, bend_step, max_roll=math.radians(sm.MAX_ROLL_DEG),
        labels=labels[:4], print_every=sm.PRINT_EVERY * sm.CONTROL_SUBSTEPS, keyboard=keyboard,
        name="ScopeController"))
    contacts = root.addObject(contact_monitor.ContactMonitor(
        constraint_solver, scope.col_dofs, scope.geometry.sphere_abscissa,
        sm.CONTACT_TIP_LENGTH or sm.SCOPE_BENDING_LENGTH,
        label=labels[4] if labels else None, name="ContactMonitor"))
    task = root.addObject(AirwayTask(tree, GOAL if goal is None else goal, probe_ctrl, axis,
                                     label=labels[5] if labels else None, name="AirwayTask"))
    print(f"  goal: nodo {task.goal_id} ({task.goal_setting}) a {task.route.length * 1000:.0f} mm lungo "
          f"l'albero, {len(task.candidates)} fondi raggiungibili")
    if with_visual:
        goal_node = root.addChild("Goal")   # sfera rossa, solo grafica
        goal_node.addObject("MeshOBJLoader", name="loader", filename="mesh/sphere.obj")
        goal_node.addObject("OglModel", src="@loader", color=[1.0, 0.0, 0.0, 1.0],
                            scale3d=[GOAL_DRAW_RADIUS] * 3, translation=list(task.goal_point))

    # --- endoscopio: resa procedurale (niente rete neurale) -----------------------------------
    camera_ctrl = None
    if with_camera:
        import endoscope_camera
        camera = endoscope_camera.EndoscopeCamera(
            wall_points, tris, fov_deg=sm.CAMERA_FOV_DEG,
            light_range=sm.CAMERA_LIGHT_RANGE or 4.0 * radius,
            texture_scale=sm.CAMERA_TEXTURE_SCALE or 2.0 * radius,
            max_distance=diag, lens_offset=radius,
            mottle=sm.CAMERA_MOTTLE, mottle_scale=sm.CAMERA_MOTTLE_SCALE or radius,
            vessels=sm.CAMERA_VESSELS, specular=sm.CAMERA_SPECULAR,
            noise=sm.CAMERA_NOISE, seed=sm.CAMERA_SEED, device=camera_device())
        print(f"=== Endoscopio: {camera_resolution}x{camera_resolution} px, campo visivo "
              f"{sm.CAMERA_FOV_DEG:g} gradi, raycasting su {camera.device}, resa procedurale ===")
        camera_ctrl = root.addObject(controller.EndoscopeController(
            camera, wall_dofs, probe_ctrl, resolution=camera_resolution,
            show_window=with_visual and sm.CAMERA_SHOW_WINDOW,
            preview_resolution=sm.CAMERA_PREVIEW_RESOLUTION,
            save_dir=sm.CAMERA_SAVE_DIR, save_every=sm.CAMERA_SAVE_EVERY, every=sm.CONTROL_SUBSTEPS,
            neural=None, name="EndoscopeController"))

    if weights:
        _add_agent(root, weights, agent_obs, camera_resolution, probe_ctrl, camera_ctrl, contacts, task)
    return root


def _add_agent(root, weights, obs_mode, camera_resolution, probe_ctrl, camera_ctrl, contacts, task):
    """Rete DQN addestrata (training_loop.py --scene simple) che guida il broncoscopio."""
    import torch
    import view_agent
    from env import ObservationBuilder
    from training_loop import DiscreteActions, device, make_q_network
    if not os.path.exists(weights):
        raise FileNotFoundError(f"pesi non trovati: {weights}")
    obs_builder = ObservationBuilder(mode=obs_mode, goal=task.goal_point, resolution=camera_resolution)
    q_net = make_q_network(obs_builder.space, len(DiscreteActions.COMMANDS))
    q_net.load_state_dict(torch.load(weights, map_location="cpu"))
    q_net.to(device).eval()
    root.addObject(view_agent.AgentController(probe_ctrl, camera_ctrl if obs_mode == "camera" else None,
                                              contacts, obs_builder, q_net, name="AgentController"))


def main(n_steps=300):
    """Headless: inserisce lo strumento dritto per n_steps passi e misura la velocita'."""
    import time
    import Sofa.Simulation
    root = Sofa.Core.Node("root")
    createScene(root, with_visual=False)
    Sofa.Simulation.init(root)
    ctrl, task = root.getObject("ScopeController"), root.getObject("AirwayTask")
    t0 = time.perf_counter()
    for _ in range(n_steps):
        ctrl.set_command(advance=1.0)
        Sofa.Simulation.animate(root, root.dt.value)
    elapsed = time.perf_counter() - t0
    pose = ctrl.get_tip_pose()
    print(f"\n{n_steps} passi in {elapsed:.2f} s -> {n_steps / elapsed:.1f} passi/s")
    print(f"punta: {np.round(pose[0:3] * 1000, 1)} mm, percorso {task.progress(pose[0:3])[0] * 1000:.1f} mm, "
          f"contatto {root.getObject('ContactMonitor').last.total_force:.3f} N")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
