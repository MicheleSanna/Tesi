"""
Ambiente gymnasium per le scene del broncoscopio:
reset() -> (obs, info), step(action) -> (obs, reward, terminated, truncated, info), close().

SCENA: parametro scene di MazeEnv (default SCENE, sotto)
  "maze"   -> scene_maze.py: polmoni (o labirinto) + broncoscopio; goal = punto GOAL
  "simple" -> scene_simple.py: solo i tubi delle vie aeree, stesso broncoscopio; goal = fondo di
              un bronco (parametro goal: "deepest", "random" = uno a caso a ogni episodio, o id del
              nodo di albero.json; None = scene_simple.GOAL)

AZIONE (4 valori in [-1, 1], come BronchoscopeController.set_command; sono incrementi per passo)
  Un'azione dura scene_maze.DT_REF (10 ms): con DT piu' piccolo step() esegue CONTROL_SUBSTEPS
  passi di simulazione con lo stesso comando (gli incrementi per passo sono gia' scalati).
  [avanzamento, rotazione attorno all'asse, leva su/giu', leva sinistra/destra]
  Con CABLE_WAYS = 2 (broncoscopio standard) l'ultimo valore viene ignorato.

OSSERVAZIONE: si sceglie con OBS_MODE (sotto)
  "state"  -> 18 valori:
              [0:7]   posa della punta: x, y, z [m], qx, qy, qz, qw
              [7:11]  comandi: inserimento [m], rotazione [rad], leva su/giu', leva sx/dx [-1, 1]
              [11:13] spinta [N] e coppia [N*m] della mano sullo strumento (resistenza sentita)
              [13:15] forza di contatto con le pareti [N]: parte distale, resto dello strumento
              [15:18] vettore punta -> GOAL [m] nel sistema di riferimento della punta
  "camera" -> dizionario con due campi, come vedrebbe un endoscopio reale:
              "image"  uint8 (canali, H, W): le ultime FRAME_STACK immagini dell'endoscopio
                       (impilate lungo i canali, la piu' recente per ultima: dalla differenza tra
                       immagini consecutive la rete puo' capire come si sta muovendo)
              "vector" float32 [spinta [N], coppia [N*m], leva su/giu', leva sx/dx]: quello che
                       l'operatore sente con la mano e la posizione delle leve
              Niente posizione ne' goal: l'agente deve orientarsi solo con quello che vede.

RICOMPENSA
  progresso - penalita' di contatto:
    progresso = "maze": spostamento della punta lungo +Y in questo passo, in millimetri
                "simple": strada fatta in questo passo lungo l'albero dei bronchi verso il goal,
                in millimetri (entrare in un ramo sbagliato la fa diminuire)
    penalita' = contact_monitor.contact_penalty() con i pesi di CONTACT_PENALTY (sotto): forza
                delle pareti sulla parte distale e sullo shaft oltre una tolleranza, e
                opzionalmente lunghezza strisciata lungo le pareti
  Se una singola sfera dello strumento preme piu' di MAX_CONTACT_FORCE l'episodio termina
  (rischio di lesione) con un'ulteriore penalita' UNSAFE_PENALTY.
  Solo "simple": l'episodio termina anche quando la punta arriva al goal (+GOAL_BONUS) o esce
  dalle vie aeree attraversando la parete (-ESCAPE_PENALTY).

INFO
  info["tip_pose"]: posa della punta [x, y, z, qx, qy, qz, qw] (per stampe e analisi)
  info["progress"], info["contact_penalty"], info["contact_terms"]: parti del reward
  info["contact_force"], info["tip_contact_force"], info["max_contact_force"]: forze [N]
  solo "simple": info["route_progress"] [m], info["on_route"], info["goal_reached"],
  info["escaped"]; in reset() info["goal"] (id del nodo)

USO
  python env.py [maze|simple]     -> un episodio con azioni casuali
"""

import importlib
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

import Sofa
import Sofa.Core
import Sofa.Simulation

import scene_maze
from contact_monitor import ContactInfo, contact_penalty, unsafe_contact

# Scene disponibili: nome -> modulo con createScene(root, with_visual, with_camera, ...)
SCENES = {"maze": "scene_maze", "simple": "scene_simple"}
SCENE = "maze"         # scena di default

# fondo del canale di maze4.1 (il canale e' cieco: l'unica apertura e' l'ingresso su -Y)
GOAL = np.array([0.05, 0.51, 0.0]) * scene_maze.MESH_SCALE   # [m]
MAX_STEPS = 500

# --- Penalita' per il contatto con le pareti (vedi contact_monitor.contact_penalty) ----------
# Il progresso vale al massimo ~0.75 mm/passo (TRANSLATION_STEP = meta' raggio): con questi pesi
# premere 0.5 N con la punta costa quanto avanzare di 1 mm.
CONTACT_PENALTY = dict(
    tip_weight=2.0,          # per N di forza sulla parte distale (sezione di curvatura)
    tip_tolerance=0.01,      # [N] forza sulla punta tollerata (appoggio leggero)
    shaft_weight=0.5,        # per N di forza sul resto dello strumento
    shaft_tolerance=0.05,    # [N] lo shaft appoggia per forza nelle curve: si tollera un po'
    length_weight=0.0,       # per mm di strumento a contatto con le pareti (0 = disattivato)
    exponent=1.0,            # 1 = lineare, 2 = penalizza molto di piu' i picchi di forza
)
MAX_CONTACT_FORCE = 1.0      # [N] forza su una sfera oltre la quale l'episodio termina (None = mai)
UNSAFE_PENALTY = 10.0        # penalita' aggiuntiva quando l'episodio termina per forza eccessiva
GOAL_BONUS = 100.0           # "simple": premio quando la punta arriva al goal
ESCAPE_PENALTY = 10.0        # "simple": la punta e' uscita dalle vie aeree (ha attraversato la parete)

# --- Osservazione ---------------------------------------------------------------------------
OBS_MODE = "state"     # "state" (12 valori) oppure "camera" (immagini dell'endoscopio + forza)
CAMERA_IMAGE = "gray"  # solo "camera": "gray" (1 canale), "rgb" (3 canali) o "depth" (profondita')
FRAME_STACK = 2        # solo "camera": quante immagini consecutive vede la rete


class ObservationBuilder:
    """Costruisce l'osservazione dal BronchoscopeController (e dall'EndoscopeController in modo "camera").
    Usato sia da MazeEnv sia da view_agent.py, cosi' l'agente vede esattamente la stessa cosa in
    training e in visualizzazione."""

    def __init__(self, mode=None, image=None, stack=None, goal=GOAL, resolution=None):
        """resolution: lato dell'immagine [px] in modo "camera" (None = scene_maze.CAMERA_RESOLUTION)."""
        # None = valori in cima a questo file (letti adesso, cosi' si possono cambiare anche da
        # un altro script con env.OBS_MODE = "camera" prima di creare l'ambiente)
        mode = mode or OBS_MODE
        image = image or CAMERA_IMAGE
        stack = stack or FRAME_STACK
        if mode not in ("state", "camera"):
            raise ValueError(f"OBS_MODE sconosciuto: {mode!r} (usa 'state' o 'camera')")
        if image not in ("gray", "rgb", "depth"):
            raise ValueError(f"CAMERA_IMAGE sconosciuto: {image!r} (usa 'gray', 'rgb' o 'depth')")
        self.mode = mode
        self.image = image
        self.goal = np.asarray(goal, dtype=float)
        self.resolution = int(resolution or scene_maze.CAMERA_RESOLUTION)
        self.frames = deque(maxlen=stack)   # ultime immagini (si svuota a ogni reset)

        if mode == "state":
            self.space = spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32)
        else:
            channels = (3 if image == "rgb" else 1) * stack
            size = self.resolution
            self.space = spaces.Dict({
                "image": spaces.Box(0, 255, (channels, size, size), dtype=np.uint8),
                "vector": spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32),
            })

    def reset(self):
        """Nuovo episodio: dimentica le immagini precedenti."""
        self.frames.clear()

    def __call__(self, probe_ctrl, camera_ctrl=None, contacts=None):
        """Osservazione dello stato attuale. probe_ctrl: BronchoscopeController; camera_ctrl:
        EndoscopeController (solo modo "camera"); contacts: ContactMonitor (solo modo "state",
        None = forze di contatto a zero)."""
        if self.mode == "state":
            return observation(probe_ctrl, self.goal, contacts)

        rgb, depth = camera_ctrl.capture(self.resolution)
        frame = self._frame(rgb, depth, camera_ctrl.camera.optics.max_distance)
        if not self.frames:
            # primo passo dell'episodio: non ci sono immagini precedenti, si ripete la prima
            self.frames.extend([frame] * self.frames.maxlen)
        else:
            self.frames.append(frame)
        force, torque = probe_ctrl.get_coupling_load()
        _, _, levers = probe_ctrl.get_controls()
        return {"image": np.concatenate(list(self.frames), axis=0),   # (canali, H, W)
                "vector": np.array([force, torque, levers[0], levers[1]], dtype=np.float32)}

    def _frame(self, rgb, depth, max_distance):
        """Un'immagine (H, W, 3) -> (canali, H, W) uint8 nel formato scelto."""
        if self.image == "rgb":
            return np.ascontiguousarray(rgb.transpose(2, 0, 1))   # torch vuole i canali per primi
        if self.image == "gray":
            # luminanza percepita (pesi standard ITU-R BT.601)
            gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            return (gray + 0.5).astype(np.uint8)[None]
        from endoscope_camera import depth_to_image
        return depth_to_image(depth, max_distance)[None]


class MazeEnv(gym.Env):
    """Ambiente RL: l'agente comanda il broncoscopio (inserimento, rotazione, leve) e viene
    premiato per l'avanzamento della punta e penalizzato per il contatto con le pareti."""

    metadata = {"render_modes": []}

    def __init__(self, goal=None, max_steps=MAX_STEPS, obs_mode=None, contact_penalty=None,
                 max_contact_force=MAX_CONTACT_FORCE, scene=None, camera_resolution=None, deformable=None,
                 airways=None):
        """scene: "maze" o "simple" (None = SCENE); goal: "maze" = punto [m] (None = GOAL),
        "simple" = "deepest", "random" o id del nodo (None = scene_simple.GOAL);
        contact_penalty: pesi per contact_monitor.contact_penalty (None = CONTACT_PENALTY);
        max_contact_force: [N] forza oltre la quale l'episodio termina (None = mai);
        camera_resolution: lato dell'immagine in modo "camera" [px] (None = scene_maze.CAMERA_RESOLUTION);
        deformable: solo "simple", parete FEM (None = scene_simple.DEFORMABLE);
        airways: solo "simple", "tubes" o "block" (None = scene_simple.AIRWAY_MODEL)."""
        self.scene = scene or SCENE
        if self.scene not in SCENES:
            raise ValueError(f"scena sconosciuta: {self.scene!r} (usa {', '.join(SCENES)})")
        self.max_steps = max_steps
        mode = obs_mode or OBS_MODE
        self.root = Sofa.Core.Node("root")
        # la telecamera si crea solo se serve (Warp e il raycasting costano qualche secondo all'avvio)
        scene_kwargs = dict(with_visual=False, with_camera=mode == "camera")
        if self.scene == "simple":
            scene_kwargs.update(goal=goal, camera_resolution=camera_resolution, deformable=deformable,
                                airways=airways)
        importlib.import_module(SCENES[self.scene]).createScene(self.root, **scene_kwargs)
        Sofa.Simulation.init(self.root)
        # "simple": goal e progresso lungo l'albero (scene_simple.AirwayTask); "maze": nessuno
        self.task = self.root.getObject("AirwayTask") if self.scene == "simple" else None
        goal_point = self.task.goal_point if self.task is not None else (GOAL if goal is None else goal)
        self.obs = ObservationBuilder(mode=mode, goal=goal_point, resolution=camera_resolution)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = self.obs.space

        self.ctrl = self.root.getObject("ScopeController")
        self.ctrl.print_every = 0     # niente stampe a terminale durante il training
        self.contacts = self.root.getObject("ContactMonitor")
        self.penalty_weights = dict(CONTACT_PENALTY if contact_penalty is None else contact_penalty)
        self.max_contact_force = max_contact_force
        # telecamera (solo in modo "camera"; in modo "state" non esiste)
        self.camera = self.root.getObject("EndoscopeController") if self.obs.mode == "camera" else None

        self.steps = 0
        self.prev_y = 0.0
        self.prev_s = 0.0   # "simple": progresso lungo l'albero [m]

    def reset(self, seed=None, options=None):
        """Riporta tessuto, strumento, mano e leve allo stato iniziale."""
        super().reset(seed=seed)   # inizializza self.np_random
        if seed is not None:
            self.action_space.seed(seed)
        Sofa.Simulation.reset(self.root)   # riporta i nodi (tessuto, strumento, mano) all'inizio
        self.ctrl.reset_state()            # ... e lo stato del controller (inserimento, leve, cavi)
        self.contacts.reset()
        self.obs.reset()
        self.steps = 0
        pose = self.ctrl.get_tip_pose()
        self.prev_y = pose[1]
        info = {"tip_pose": pose}
        if self.task is not None:
            self.task.new_episode(self.np_random)   # nuovo goal solo con goal = "random"
            self.obs.goal = np.asarray(self.task.goal_point, dtype=float)
            self.prev_s, _ = self.task.progress(pose[0:3])
            info["goal"] = self.task.goal_id
        return self.obs(self.ctrl, self.camera, self.contacts), info

    def step(self, action):
        """Applica l'azione per CONTROL_SUBSTEPS passi di simulazione e calcola il reward."""
        command = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        substeps = []
        unsafe = False
        for _ in range(scene_maze.CONTROL_SUBSTEPS):
            self.ctrl.set_command(*command)      # set_command vale per un solo passo
            Sofa.Simulation.animate(self.root, self.root.dt.value)
            info = self.contacts.last
            substeps.append(info)
            # forza eccessiva in uno qualsiasi dei passi dell'azione
            unsafe = unsafe or unsafe_contact(info, self.max_contact_force)
            if not np.all(np.isfinite(self.ctrl.get_tip_pose())):
                break
        self.steps += 1

        obs = self.obs(self.ctrl, self.camera, self.contacts)
        pose = self.ctrl.get_tip_pose()
        diverged = not np.all(np.isfinite(pose))   # simulazione divergente
        progress = (pose[1] - self.prev_y) * 1000.0
        self.prev_y = pose[1]
        extra = {}
        if self.task is not None:
            s, on_route = self.task.progress(pose[0:3]) if not diverged else (self.prev_s, False)
            progress = (s - self.prev_s) * 1000.0   # [mm] lungo l'albero
            self.prev_s = s
            reached = self.task.reached(s, on_route)
            escaped = not diverged and self.task.escaped(pose[0:3])
            extra = dict(route_progress=s, on_route=on_route, goal_reached=reached, escaped=escaped)

        # contatto dell'azione: forze medie sui passi (la penalita' non dipende da quanti sono)
        last = substeps[-1]
        contact = ContactInfo(np.mean([c.forces for c in substeps], axis=0), last.tip_zone,
                              last.spacing, last.threshold)
        penalty, terms = contact_penalty(contact, **self.penalty_weights)
        reward = progress - penalty

        if unsafe:
            reward -= UNSAFE_PENALTY
        terminated = bool(diverged or unsafe)
        if extra:
            reward += GOAL_BONUS * extra["goal_reached"] - ESCAPE_PENALTY * extra["escaped"]
            terminated = terminated or extra["goal_reached"] or extra["escaped"]
        truncated = self.steps >= self.max_steps
        info = {"tip_pose": pose, "progress": progress, "contact_penalty": penalty,
                "contact_terms": terms, "contact_force": contact.total_force,
                "tip_contact_force": contact.tip_force, "max_contact_force": contact.max_force,
                "unsafe_contact": unsafe, **extra}
        return obs, float(reward), terminated, truncated, info

    def close(self):
        """Libera la scena SOFA."""
        Sofa.Simulation.unload(self.root)


def observation(ctrl, goal, contacts=None):
    """Osservazione "state" a 18 valori (vedi la docstring del modulo).
    ctrl: BronchoscopeController; contacts: ContactMonitor (None = forze di contatto a zero)."""
    pose = ctrl.get_tip_pose()
    insertion, roll, levers = ctrl.get_controls()
    force, torque = ctrl.get_coupling_load()
    info = contacts.last if contacts is not None else None
    contact = [info.tip_force, info.shaft_force] if info is not None else [0.0, 0.0]
    goal_rel = R.from_quat(pose[3:7]).inv().apply(goal - pose[0:3])
    return np.concatenate([pose, [insertion, roll], levers, [force, torque], contact,
                           goal_rel]).astype(np.float32)


if __name__ == "__main__":
    import sys
    env = MazeEnv(max_steps=100, scene=sys.argv[1] if len(sys.argv) > 1 else None)
    obs, info = env.reset(seed=0)
    total = 0.0
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += reward
        done = terminated or truncated
    shape = {k: v.shape for k, v in obs.items()} if isinstance(obs, dict) else obs
    print(f"passi: {env.steps}  ricompensa totale: {total:.3f}  osservazione finale: {shape}")
    print(f"ultimo passo: progresso {info['progress']:.3f} mm, penalita' contatto "
          f"{info['contact_penalty']:.3f}, forza sulle pareti {info['contact_force']:.3f} N")
    env.close()
