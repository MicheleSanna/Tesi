import sys
import os
import mesh_utilities
import numpy as np
import math
from scipy.spatial.transform import Rotation as R
import windows_keyboard
import linux_keyboard
import controller
import bronchoscope
import contact_monitor
import lung_motion
import airway_tree
# =============================================================================
# CONFIGURAZIONE - modifica qui
# =============================================================================
# Mesh tetraedrica (cartella assets).
# Polmoni (tetra.py e genera_mesh.py polmoni):
#   "polmoni"         polmoni3.0.msh         20773 nodi - uniforme
#   "polmoni_graded"  polmoni3.0_graded.msh  13982 nodi - fine vicino a trachea e bronchi
#   "polmoni_coarse"  polmoni3.0_coarse.msh   7954 nodi - come graded ma piu' grossolana,
#                                             due fondi di bronco accorciati di ~0.3 unita'
# Polmoni realistici da TC (polmoni_realistici/, vedi report.json):
#   "polmoni_realistici"  mesh.msh  113409 nodi, 553528 tetraedri - dimensioni reali, tetraedri
#                                   etichettati per tessuto (parenchima, bronchi, trachea)
#   "polmoni_realistici_graded"  stessa TC e stesse etichette, 87081 nodi, 437047 tetraedri:
#                                vie aeree meno fitte (lato 1.2-7 mm invece di 1.2 nei bronchi e
#                                3 nella trachea), soprattutto trachea e bronchi principali
MESH_VARIANT = "polmoni_realistici_graded"
MESH_FILES = {"polmoni": "polmoni3.0.msh",
              "polmoni_graded": "polmoni3.0_graded.msh", "polmoni_coarse": "polmoni3.0_coarse.msh",
              "polmoni_realistici": os.path.join("polmoni_realistici", "mesh.msh"),
              "polmoni_realistici_graded": os.path.join("polmoni_realistici_graded", "mesh.msh")}
# percorso relativo a questo script, cosi' la scena si carica anche se runSofa viene lanciato
# da un'altra cartella
MESH_FILE = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"), MESH_FILES[MESH_VARIANT])
UP_AXIS = 2                   # asse verticale: 2 = Z (default di Blender), 1 = Y

# Scala, rotazione e posa iniziale del broncoscopio dipendono dalla mesh.
# MESH_SCALE: fattore per portare la mesh in metri (0.001 se e' in mm)
# MESH_ROTATION_DEG: rotazione della mesh attorno all'asse verticale, applicata al caricamento
# Misure dello strumento scritte in unita' mesh * MESH_SCALE, cosi' restano coerenti se cambi scala.
# PROBE_RADIUS = raggio esterno del broncoscopio; PROBE_START = posizione iniziale della punta,
#   appena fuori dall'imboccatura (None = automatico, proporzionale alla dimensione della mesh)
# SCOPE_LENGTH = lunghezza inseribile dello strumento: deve bastare a raggiungere il fondo del
#   canale / dei bronchi (all'inizio e' tutta fuori, dentro il tubo introduttore)
# Valori validi per tutte le mesh salvo dove il ramo della mesh li cambia:
MESH_ALIGN_TRACHEA = False    # True = orienta e posiziona la mesh a partire dall'asse della trachea
TISSUE_YOUNG_MODULUS = None   # {etichetta del tetraedro: modulo di Young [Pa]}; None = YOUNG_MODULUS ovunque
TISSUE_GRAVITY = True         # peso del tessuto
FIX_OUTER_SURFACE = False     # True = vincola la superficie esterna invece della "base" (FIX_BOTTOM_FRACTION)
LUMEN_FACE_TAGS = None        # etichette dei triangoli delle pareti del lume (None = tutta la superficie)
AIRWAY_COLLIDER_FILE = None   # mesh semplificata delle vie aeree per AIRWAY_COLLIDER = "mesh" (None = non c'e')
AIRWAY_TREE_FILE = None       # albero dei bronchi (json) per AIRWAY_COLLIDER = "tree" (None = non c'e')

if MESH_VARIANT.startswith("polmoni_realistici"):
    # Polmoni segmentati da una TC (report.json: caso ATM_001, probabilmente dal dataset ATM'22),
    # in mm, nelle coordinate del paziente DICOM (LPS): +x = sinistra, +y = dietro, +z = verso la
    # testa. Verificato sulla mesh: il polmone piu' grande (il destro) sta a -x, i punti piu' bassi
    # (i recessi costofrenici, che sono posteriori) a +y, e la trachea scendendo va all'indietro.
    # Al caricamento la mesh viene ruotata con l'asse della trachea lungo la direzione di
    # inserimento della sonda (+Y della scena) e il davanti del
    # paziente in alto (+Z): paziente supino, gravita' verso la schiena, alto dell'immagine
    # dell'endoscopio = davanti. Poi viene traslata con l'imboccatura della trachea (il taglio
    # della TC in cima) appena davanti alla punta del broncoscopio.
    MESH_SCALE = 0.001                 # mm -> m
    MESH_ROTATION_DEG = 0.0            # (l'orientamento lo da' MESH_ALIGN_TRACHEA)
    MESH_UPSIDE_DOWN = False
    MESH_ALIGN_TRACHEA = True
    MESH_ANTERIOR = [0.0, -1.0, 0.0]   # direzione "davanti" del paziente nelle coordinate della mesh
    TRACHEA_TAG = 5                    # etichetta dei tetraedri della parete di trachea e bronchi principali
    TRACHEA_AXIS_LENGTH = 0.06         # [m] tratto di trachea usato per stimarne l'asse (carena a ~11 cm)
    # Diametro della sonda 3 mm = broncoscopio ultrasottile (gli standard sono 5-6 mm); il lume
    # della trachea qui e' largo ~17-20 mm. Con 3 mm restano validi i parametri dello strumento
    # (rigidezze, cavi) tarati finora.
    PROBE_RADIUS = 0.0015
    PROBE_START = None                 # calcolata dall'imboccatura della trachea
    SCOPE_LENGTH = 0.30                # [m] trachea ~11 cm + bronchi
    # Etichette dei tetraedri (report.json, "legenda_celle"); il lume (2, 4) e' vuoto.
    # Ordini di grandezza: parenchima pochi kPa, parete dei bronchi decine di kPa, trachea e
    # bronchi principali (con gli anelli di cartilagine) molto piu' rigidi. Contrasti molto forti
    # rallentano la convergenza del gradiente coniugato (LINEAR_SOLVER = "iterative").
    TISSUE_NAMES = {1: "parenchima", 3: "parete bronchi intrapolmonari",
                    5: "parete trachea e bronchi principali"}
    TISSUE_YOUNG_MODULUS = {1: 5.0e3, 3: 5.0e4, 5: 5.0e5}
    # La forma della TC e' gia' quella che il polmone ha sotto il proprio peso: aggiungere la
    # gravita' lo farebbe "afflosciare" una seconda volta (con E = 5 kPa di vari mm).
    TISSUE_GRAVITY = False
    # Il polmone e' contenuto nella gabbia toracica (pleura) e la trachea nel mediastino: si
    # vincola tutta la superficie esterna. Sono i triangoli marcati con etichetta < 10 nel file
    # (report.json: tag = 10 * a + b con a = 0 = esterno).
    FIX_OUTER_SURFACE = True
    OUTER_FACE_TAGS = (1, 3, 5)
    # Facce tra il lume (2 = bronchi intrapolmonari, 4 = trachea e bronchi principali) e una parete:
    # 23, 25, 34, 45. Con i polmoni rigidi sono le sole che collidono e che vede la telecamera.
    LUMEN_FACE_TAGS = (23, 25, 34, 45)
    # Albero dei bronchi semplificato della stessa TC (assets/airways/albero_ATM_001, stesse
    # coordinate in mm della mesh): tubi a 10 lati lungo la linea mediana, con il raggio misurato
    # (vedi AIRWAY_COLLIDER). "tubi_cavi" = tubi con parete, "tubi" = solo il lume pieno;
    # albero.json = i segmenti con il loro raggio.
    #   albero_ATM_001     prima versione: tubi uniti con molti triangoli a scheggia (15% alti
    #                      meno di 0.05 mm); la superficie interna dei tubi cavi = i tubi pieni
    #   albero_ATM_001_v2  giunzioni (gomiti, biforcazioni) costruite apposta, nessun triangolo
    #                      sotto 0.1 mm; stesso albero.json, nodi spostati fino a ~4 mm dove le
    #                      giunzioni lo richiedevano. La superficie interna non coincide con i
    #                      tubi pieni: si riconosce con l'albero (airway_tree.inner_wall_triangles)
    AIRWAY_COLLIDER_FILE = os.path.join("airways", "albero_ATM_001_v2", "tubi_cavi", "tubi.obj")
    AIRWAY_TREE_FILE = os.path.join("airways", "albero_ATM_001", "albero.json")
else:
    # polmoni3.0: la trachea e' un canale a sezione rettangolare lungo +X (prima della rotazione),
    # largo 0.43 e alto 0.215 unita' mesh, con asse in y = 0, z ~ 0.318 e imboccatura a x ~ -4.55.
    # La rotazione di 90 gradi porta l'imboccatura su -Y e la trachea lungo +Y (stessa
    # convenzione per la sonda e per il reward +Y dell'ambiente RL).
    # Scala: diametro della sonda (3 mm) = meta' del lato minore della trachea -> trachea
    # 6 x 12 mm, polmoni ~25 cm.
    # MESH_UPSIDE_DOWN capovolge il modello (rotazione di 180 gradi attorno all'asse della trachea,
    # non uno specchio, che invertirebbe i tetraedri): la trachea passa da z ~ +0.318 a z ~ -0.318,
    # nella meta' bassa del modello, e i due polmoni si scambiano di lato.
    TRACHEA_SIZE = 0.215               # lato minore del canale della trachea [unita' mesh]
    MESH_SCALE = 4 * 0.0015 / TRACHEA_SIZE
    MESH_ROTATION_DEG = 90.0
    MESH_UPSIDE_DOWN = True
    PROBE_RADIUS = TRACHEA_SIZE / 4 * MESH_SCALE   # [m] diametro = meta' della trachea
    trachea_z = -0.318 if MESH_UPSIDE_DOWN else 0.318
    PROBE_START = [0.0, -4.66 * MESH_SCALE, trachea_z * MESH_SCALE]  # [m] punta appena fuori dall'imboccatura
    SCOPE_LENGTH = 0.25                # [m] trachea ~13 cm + bronchi fino a ~10 cm

YOUNG_MODULUS = 3.0e4         # [Pa] rigidezza del materiale (~silicone morbido)
POISSON_RATIO = 0.45          # quasi incomprimibile, tipico dei tessuti
DENSITY = 1000.0              # [kg/m^3]
FIX_BOTTOM_FRACTION = 0.27   # vincola i nodi nel 2% piu' basso del labirinto (la "base")

# Pressione uniforme e costante sulla superficie ESTERNA del labirinto (non sulle pareti del
# canale), sempre perpendicolare alla superficie anche quando si deforma.
# > 0 comprime, < 0 tira verso l'esterno, 0 = disattivata. Riferimento: E = 30 kPa.
EXTERNAL_PRESSURE = 1000.0    # [Pa]  (1 kPa ~ 7.5 mmHg)

# Passo temporale. Nessun punto dello strumento deve spostarsi in un passo piu' di
# alarmDistance - contactDistance (0.6 mm con la sonda da 3 mm): un contatto viene creato solo per
# i triangoli che a inizio passo sono entro alarmDistance, e una punta che "salta" piu' in la'
# attraversa la parete senza vederla. In prova, alla carina, la punta che si piega e spinge
# arrivava a 0.2-0.3 m/s: 2-3 mm per passo con DT = 0.01 (e la parete e' spessa ~1 mm).
# I comandi (TRANSLATION_STEP, ROTATION_STEP_DEG, BEND_STEP, velocita' dei cavi) sono tarati per
# passi da DT_REF: con un DT piu' piccolo vengono scalati in proporzione, cosi' velocita' di
# avanzamento, rotazione e piegatura in mm/s, gradi/s, corsa/s restano le stesse. Una "azione"
# (tastiera o RL) dura sempre DT_REF: l'ambiente RL esegue CONTROL_SUBSTEPS passi per azione.
DT = 0.01                     # [s] time step
DT_REF = 0.01                 # [s] passo a cui sono riferiti i comandi e una azione dell'RL
CONTROL_SUBSTEPS = max(1, round(DT_REF / DT))

# Distanze di contatto, in frazioni del raggio della sonda (1.5 mm):
#   ALARM_DISTANCE_RATIO   = entro questa distanza un triangolo genera un contatto (0.5 -> 0.75 mm)
#   CONTACT_DISTANCE_RATIO = distanza a cui il contatto viene mantenuto (0.1 -> 0.15 mm)
# La differenza delle due e' il massimo spostamento per passo senza attraversare la parete.
ALARM_DISTANCE_RATIO = 0.667
CONTACT_DISTANCE_RATIO = 0.033
# Contatto sfere dello strumento / pareti:
#   "triangles" = MinProximityIntersection, pareti fatte di soli triangoli. Il test sfera-triangolo
#                 crea un contatto solo se la proiezione del centro della sfera cade DENTRO il
#                 triangolo: su uno spigolo convesso (visto dal lume: carena, creste, bordi tra
#                 tubi uniti, triangoli a scheggia) resta un cuneo in cui la sfera non vede
#                 nessuno dei due triangoli e puo' entrare nella parete senza contatto.
#   "lmd"       = LocalMinDistance con triangoli, spigoli e vertici sulle pareti: copre anche
#                 spigoli e vertici, e i "coni" di LocalMinDistance scartano i contatti doppi (uno
#                 spigolo vale solo dove nessuno dei suoi triangoli vede la sfera, un vertice solo
#                 dove non la vede nessuno spigolo).
WALL_CONTACT = "triangles"

# Solutore dei vincoli (contatti + cavi), nome del componente SOFA senza "ConstraintSolver":
#   "BlockGaussSeidel" = Gauss-Seidel a blocchi (quello usato con la sonda rigida)
#   "NNCG"             = gradiente coniugato non lineare non liscio: converge molto prima quando
#                        tanti contatti sono accoppiati da uno strumento rigido (lo strumento
#                        incastrato e inflesso nelle vie aeree)
CONSTRAINT_SOLVER = "BlockGaussSeidel"
CONSTRAINT_ITERATIONS = 500
CONSTRAINT_TOLERANCE = 1e-6

# Polmoni rigidi: True = niente materiale deformabile, le pareti sono una superficie di triangoli
# che il broncoscopio tocca ma non sposta (molto piu' veloce, contatti esatti: cede solo lo
# strumento). False = tessuto deformabile (FEM), con le impostazioni qui sotto.
LUNG_RIGID = True
# Movimento predeterminato dei polmoni rigidi (lung_motion.py): None = fermi. Altrimenti una
# funzione (posizioni a riposo, SceneInfo) -> LungMotion, ad esempio un respiro di 1 cm ogni 4 s:
#   LUNG_MOTION = lambda rest, info: lung_motion.Breathing(rest, info, amplitude=0.01, period=4.0)
LUNG_MOTION = lambda rest, info: lung_motion.Breathing(rest, info, amplitude=0.03, period=4.0)
# Cedevolezza della superficie dei polmoni rigidi: ogni nodo e' legato alla sua posizione (di
# riposo o del movimento prescritto) da una molla indipendente, con rigidezza proporzionale
# all'area di superficie che rappresenta. E' uno strato di contatto, non un tessuto: con 2.5e9
# Pa/m una forza di 1 N su una sfera dello strumento affonda la parete di ~0.2 mm.
# Serve: con pareti perfettamente rigide (None) i contatti sono vincoli "duri" e ridondanti
# (ogni sfera tocca piu' triangoli), Gauss-Seidel non converge appena la punta si incastra
# (in prova all'imbocco dei bronchi dopo la carena: ~100 contatti, forze di centinaia di N).
# Con molle indipendenti la correzione UncoupledConstraintCorrection e' esatta.
LUNG_WALL_STIFFNESS = 2.5e9   # [Pa/m] (pressione per metro di affondamento); None = rigide
# Superficie dei polmoni (rigidi o deformabili): solo le pareti del lume (LUMEN_FACE_TAGS, se la mesh ha le
# etichette) invece di tutta la superficie della mesh. La superficie esterna non serve (lo
# strumento sta nel lume) ed e' dannosa: la parete delle vie aeree e' spessa ~1 mm, meno del
# raggio della sonda. In prova, alla carina, la punta affondava di poco piu' di mezzo spessore, il
# triangolo piu' vicino diventava quello ESTERNO e il contatto la spingeva fuori dalle vie aeree.
# Senza superficie esterna il contatto la riporta sempre verso il lume (finche' il centro della
# sfera non supera la parete). Toglie anche i contatti inutili e i triangoli neri della
# telecamera dove la parete e' spessa un solo tetraedro.
LUNG_LUMEN_ONLY = True
# Con che cosa collide lo strumento (la mesh dei polmoni resta comunque per grafica, telecamera e,
# se deformabile, meccanica):
#   None   = con la mesh dei polmoni (le pareti del lume, vedi LUNG_LUMEN_ONLY)
#   "mesh" = con i tubi dell'albero dei bronchi (AIRWAY_COLLIDER_FILE, una mesh di triangoli).
#            I tubi seguono i polmoni:
#            - rigidi: stesso movimento prescritto (LUNG_MOTION) e cedevolezza (LUNG_WALL_STIFFNESS);
#            - deformabili: agganciati ai tetraedri con una BarycentricMapping (le forze di contatto
#              sui tubi tornano sul tessuto attraverso la mapping).
#   "tree" = direttamente con l'albero (AIRWAY_TREE_FILE, airway_tree.py), senza triangoli: il
#            centro di ogni sfera dello strumento non puo' allontanarsi dall'asse del suo tratto
#            di via aerea piu' di (raggio del tratto - raggio della sonda). Il vincolo e' un
#            contatto con una sferetta messa a ogni passo sulla parete del tubo davanti alla sfera
#            (stessi solutore, attrito e misura delle forze). I nodi dell'albero seguono i polmoni
#            come i tubi di "mesh", ma con i polmoni deformabili il contatto NON spinge il tessuto
#            (l'albero si muove con lui ma lo strumento non lo deforma).
# Se la mesh non ha il file richiesto si torna alla collisione con i polmoni.
AIRWAY_COLLIDER = "mesh"
# "tree": i bronchi piu' stretti della sonda (raggio < raggio della sonda) la bloccherebbero; il
# centro delle sfere puo' comunque allontanarsi dall'asse almeno di questo [m] (0 = la sonda
# resta sull'asse dei bronchi stretti, come se si dilatassero quanto basta).
AIRWAY_TREE_MIN_CLEARANCE = 0.3e-3
AIRWAY_TREE_PLANES = 6                 # piani attorno all'asse per ogni sfera (prisma inscritto nel tubo)
# piani accesi solo entro questa distanza dal centro della sfera [m]: ogni vincolo acceso costa, ma
# deve superare lo spostamento massimo di una sfera in un passo (punta che scatta a 1 m/s: 10 mm
# con DT 0.01). None = tutti accesi.
AIRWAY_TREE_REACH = 4.0e-3
# vincoli disponibili (riassegnati a ogni passo ai piani accesi): il costo del problema dei vincoli
# cresce con il quadrato di quelli usati, quelli liberi non costano. None = uno per ogni piano.
AIRWAY_TREE_SLOTS = 600
AIRWAY_TREE_RADIUS_KEY = "raggio_mm"   # raggio dei tratti: "raggio_mm" (da area) o "raggio_inscritto_mm"
# "mesh": con i tubi cavi collide solo la superficie interna (la parete e' spessa ~1 mm, meno del raggio
# della sonda: con anche la faccia esterna si ripresenterebbe il problema di LUNG_LUMEN_ONLY).
# Si riconosce perche' coincide con la superficie dei tubi pieni (cartella "tubi" accanto).
AIRWAY_INNER_ONLY = True
AIRWAY_SHOW = True                       # "mesh": mostra il collider nella grafica
AIRWAY_COLOR = [0.2, 0.6, 1.0, 0.35]     # RGBA: azzurro semitrasparente (i polmoni sono rossi)

# Solutore del sistema lineare del labirinto (solo polmoni deformabili):
#   "direct"    = SparseLDLSolver + GenericConstraintCorrection: esatto, contatti accurati, lento
#   "iterative" = CGLinearSolver + UncoupledConstraintCorrection: approssimato, molto piu' veloce
LINEAR_SOLVER = "direct"
CG_ITERATIONS = 50            # solo per "iterative": iterazioni massime del gradiente coniugato
USE_MULTITHREADING = False     # versioni parallele (plugin MultiThreading) di FEM e collisioni

# FEM del labirinto su GPU (plugin SofaCUDA, precisione singola):
#   "auto" = usa CUDA solo se il plugin SofaCUDA e una GPU NVIDIA sono disponibili
#   True / False = forza GPU / CPU
# Si puo' scegliere anche senza modificare il file: SOFA_USE_CUDA=auto|1|0 python main.py
# Con CUDA restano su CPU collisioni, contatti, pressione esterna e sonda; conviene solo con
# mesh grandi (decine di migliaia di nodi). Richiede LINEAR_SOLVER = "iterative".
USE_CUDA = False #os.environ.get("SOFA_USE_CUDA", "auto")
print("CUDA: ", USE_CUDA)
CUDA_CG_TOLERANCE = 1e-6      # in precisione singola la tolleranza 1e-9 del CG non si raggiunge

# --- Broncoscopio (bronchoscope.py) --------------------------------------------------------
# Raggio, lunghezza e punto di partenza sono impostati sopra in base alla mesh.
# Valori di riferimento: un broncoscopio vero da 5-6 mm ha una sezione di curvatura di 3-4 cm che
# si piega di 180 gradi su e 130 giu'. Qui lo strumento e' scalato come la mesh (diametro 3 mm).
PROBE_START_YAW_DEG = 90.0    # direzione di inserimento: 0 = verso +X, 90 = verso +Y (dentro il canale)

SCOPE_BENDING_LENGTH = 0.015          # [m] sezione di curvatura distale
SCOPE_ELEMENT_LENGTH = 0.005          # [m] lunghezza delle travi dello shaft
SCOPE_BENDING_ELEMENTS = 6            # travi ("vertebre") della sezione di curvatura
# Rigidezza a flessione EI [N*m^2]. Lo shaft deve essere abbastanza rigido da poter essere spinto
# (Euler: un tratto libero di 2 cm regge ~25 N di punta) ma adattarsi alle curve dei bronchi; la
# sezione di curvatura e' 20 volte piu' morbida, cosi' i cavi la piegano senza piegare lo shaft.
# Non va resa molto piu' morbida: il suo carico di punta critico pi^2 EI / (4 L^2) (0.55 N con
# questi valori) deve stare vicino alla spinta massima della mano. Con EI = 2e-5 (0.22 N) la
# punta spinta contro la carena si ripiegava di scatto e la simulazione divergeva.
SHAFT_BENDING_STIFFNESS = 1.0e-3
BENDING_SECTION_STIFFNESS = 5.0e-5
CHANNEL_RADIUS = None                 # [m] canale di lavoro (None = 0.4 * raggio)
SCOPE_DENSITY = 1100.0                # [kg/m^3]
SCOPE_GRAVITY = False                 # peso dello strumento (trascurabile, vedi bronchoscope.py)

# Cavi tendinei (CableConstraint di SoftRobots)
CABLE_WAYS = 4                # 2 = su/giu' (broncoscopio standard), 4 = anche sinistra/destra (robotico)
MAX_BEND_DEG = 180.0          # curvatura con la leva a fondo corsa
MAX_CABLE_FORCE = 7.0        # [N] tensione massima di un cavo (curvatura libera a 180 gradi: ~10 N)
CABLE_SLACK_DEG = 10.0        # gioco della leva attorno al neutro (punta "molle" a leva neutra)
# Modello del cavo (bronchoscope.ScopeParams.cable_model):
#   "elastic"      filo elastico tra leva e punta: tensione = k_cavo * (accorciamento della leva -
#                  accorciamento reale), tra 0 e MAX_CABLE_FORCE. Contro una parete la punta cede
#                  gradualmente e un cavo lasco non tira mai.
#   "force"        la leva impone direttamente la tensione del cavo che tira (fondo corsa =
#                  MAX_CABLE_FORCE); contro una parete la punta cede del tutto.
#   "displacement" vecchio modello: la leva impone la lunghezza del cavo (vincolo cinematico).
CABLE_MODEL = "force"
CABLE_STIFFNESS_RATIO = 4.0   # rigidezza del filo / rigidezza della sezione di curvatura vista dal cavo
# Dove agiscono i cavi (bronchoscope.ScopeParams.cable_actuation):
#   "direct"     sulla trave vera, risolti insieme ai contatti (modello CABLE_MODEL)
#   "rest_shape" trucco di TIRREX.Endoscopy: la leva comanda la forma A RIPOSO della trave vera
#                (arco a curvatura costante, come la piegherebbero i cavi in aria), che quindi
#                non ha cavi e contro una parete cede con la sola rigidezza della sezione di
#                curvatura. CABLE_MODEL viene ignorato.
#   "rest_shape_sim" come TIRREX alla lettera: la forma a riposo e' quella di una seconda trave
#                simulata piegata dai cavi. Solo per confronto: in prova la trave fantasma diverge.
CABLE_ACTUATION = "direct"
# Collider dello strumento: "spheres" = fila di sfere sovrapposte (una ogni raggio),
# "capsules" = una capsula per trave (plugin CollisionOBBCapsule, NewProximityIntersection)
SCOPE_COLLIDER = "spheres"

# Mano dell'operatore: molla mano -> base dello strumento. Spinta massima = rigidezza * offset.
HAND_STIFFNESS = 1000.0               # [N/m]
HAND_MAX_PUSH_OFFSET = 1.0e-3         # [m]  -> spinta massima 1 N (in broncoscopia ~1-5 N, qui le
                                      #         vie aeree sono scalate a ~1/3)
HAND_ANGULAR_STIFFNESS = 5.0          # [N*m/rad] alta: la base regge una leva di decine di cm
HAND_MAX_ROLL_OFFSET_DEG = 0.3        # [gradi] -> coppia massima di rotazione ~26 mN*m
MAX_ROLL_DEG = 180.0                  # rotazione massima dello strumento in ciascun verso

# Comandi (tastiera / RL): incrementi per passo DT_REF con comando = 1 (con DT < DT_REF ogni passo
# di simulazione ne applica la frazione DT / DT_REF)
TRANSLATION_STEP = None       # [m] avanzamento per passo (None = meta' raggio)
ROTATION_STEP_DEG = 2.0       # [gradi] rotazione dello strumento per passo
BEND_STEP = 0.02              # frazione della corsa della leva per passo (0.02 -> 50 passi = 0.5 s da 0
                              # a fondo corsa; piu' veloce la punta "frusta", vedi bronchoscope.py)
CABLE_RATE = 0.02             # variazione massima dell'accorciamento di un cavo per passo, come
                              # frazione della corsa (ScopeParams.max_cable_rate)
FRICTION = 0.1                # coefficiente di attrito strumento/pareti (mucosa bagnata: 0.05-0.2)

INTRODUCER_GAP = 1.0e-3       # [m] distanza tra la fine del tubo introduttore e il tessuto

# Contatti strumento-pareti misurati per il reward (contact_monitor.py)
CONTACT_TIP_LENGTH = None     # [m] parte distale che conta come "punta" (None = sezione di curvatura)

PRINT_EVERY = 10              # stampa la posa della sonda ogni N azioni (passi da DT_REF; 0 = mai)

# --- Endoscopio: telecamera simulata sulla punta della sonda (endoscope_camera.py) -------------
# Con runSofa apre una finestra separata con l'immagine dell'endoscopio, aggiornata a ogni passo.
# Nel training viene creata solo se l'ambiente usa OBS_MODE = "camera" (vedi env.py).
CAMERA_ENABLED = True            # True = telecamera attiva quando c'e' l'interfaccia grafica
CAMERA_RESOLUTION = 64           # [px] lato dell'immagine vista dall'agente RL
CAMERA_FOV_DEG = 120.0           # campo visivo (endoscopi reali: 100-140 gradi), ottica fisheye
CAMERA_LIGHT_RANGE = None        # [m] distanza a cui una parete appare ben illuminata (None = 4 raggi sonda)
CAMERA_TEXTURE_SCALE = None      # [m] dimensione delle maglie dei vasi (None = 2 raggi sonda)
CAMERA_NOISE = 0.01              # rumore del sensore (deviazione standard, luminosita' in [0, 1])
CAMERA_SEED = 0                  # seme della texture dei vasi (cambiarlo = un altro "paziente")
CAMERA_MOTTLE = 1.0              # macchie leggere della mucosa: 0 = colore uniforme, 1 = +-15% di
                                 # luminosita' (macchie leggere, danno punti di riferimento)
CAMERA_MOTTLE_SCALE = None       # [m] dimensione delle macchie (distanza tipica tra due macchie
                                 # vicine; None = 1 raggio sonda). Piu' piccolo = macchie piu' fitte
CAMERA_VESSELS = 0.0             # vasi sanguigni: 0 = assenti (come di solito nelle broncoscopie
                                 # reali), 1 = rete di vasi ben visibile, valori intermedi = piu' tenui
CAMERA_SPECULAR = 0.8            # intensita' dei riflessi della luce sulla mucosa bagnata (era 0.6)
CAMERA_SHOW_WINDOW = True        # finestra OpenCV con anteprima, vista dell'agente e profondita'
CAMERA_PREVIEW_RESOLUTION = 320  # [px] lato dell'anteprima ad alta risoluzione nella finestra
CAMERA_SAVE_DIR = None           # cartella dove salvare le immagini (None = non salvare), es.
                                 # "endoscope_frames"; si usa anche se la finestra non si apre
CAMERA_SAVE_EVERY = 1            # salva un'immagine ogni N passi

# Come si ottiene l'immagine a colori dell'endoscopio:
#   "procedural" = mucosa (macchie/vasi: CAMERA_MOTTLE/VESSELS) + luce sulla punta (endoscope_camera.py): ~1 ms per immagine
#   "neural"     = rete neurale broncho-sim2real (neural_render.py): trasforma la profondita' in
#                  un'immagine simile a una broncoscopia reale. ~0.27 s per immagine con 8 passi
#                  (RTX 3050): nella GUI gira in parallelo alla simulazione, nel training la rallenta
#                  molto. Richiede i pesi addestrati (best.pt, non ancora pubblicati dall'autore).
CAMERA_RENDERER = "procedural"
NEURAL_CHECKPOINT = "weights/random_weights.pt"   # percorso dei pesi (relativo a questa cartella o
                                 # assoluto). Quello predefinito contiene pesi CASUALI (rumore
                                 # colorato), creati con "python neural_render.py": sostituiscilo
                                 # con best.pt quando disponibile
NEURAL_RESOLUTION = 256          # [px] immagine generata dalla rete (addestrata a 256; multiplo di 16)
NEURAL_STEPS = 8                 # passi di integrazione: 100 = qualita' piena (~6 s), 4-8 = veloce
NEURAL_SOLVER = "euler"          # "euler" (1 valutazione per passo) o "heun" (2, piu' preciso)
NEURAL_COMPILE = True            # torch.compile: -30% di tempo, ~1 minuto di compilazione la prima volta
NEURAL_SEED = 0                  # seme del rumore iniziale (fisso: immagini coerenti nel tempo)


def _cuda_device_available():
    """True se il driver NVIDIA vede almeno una GPU (senza dipendere da torch o altro)."""
    import ctypes
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int(0)
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def resolve_use_cuda():
    """Interpreta USE_CUDA ("auto", True/False o stringhe come "1"/"0") e restituisce un bool."""
    choice = str(USE_CUDA).strip().lower()
    if choice in ("0", "false", "no", "off"):
        return False
    forced = choice in ("1", "true", "yes", "on")
    if not forced and choice != "auto":
        raise ValueError(f"USE_CUDA sconosciuto: {USE_CUDA!r} (usa auto, 1 o 0)")

    if LINEAR_SOLVER != "iterative":
        if forced:
            raise ValueError('USE_CUDA richiede LINEAR_SOLVER = "iterative" '
                             "(SparseLDLSolver non ha una versione CUDA)")
        print(f'[CUDA] disattivato: LINEAR_SOLVER = "{LINEAR_SOLVER}" non e\' supportato su GPU')
        return False

    import Sofa.Core
    import SofaRuntime
    reason = None
    if not _cuda_device_available():
        reason = "nessuna GPU NVIDIA o driver CUDA trovato"
    elif not SofaRuntime.importPlugin("SofaCUDA.Component"):
        reason = "plugin SofaCUDA non disponibile in questa installazione di SOFA"
    elif "CudaVec3f" not in Sofa.Core.ObjectFactory.getComponent("MechanicalObject").templates:
        reason = "il plugin SofaCUDA non registra il template CudaVec3f"
    if reason:
        if forced:
            raise RuntimeError(f"USE_CUDA forzato ma {reason}")
        print(f"[CUDA] disattivato: {reason}")
        return False
    return True


def create_keyboard():
    """Lettore della tastiera adatto al sistema operativo (None se non supportato)."""
    if sys.platform == "win32":
        return windows_keyboard.WindowsKeyboard()
    if sys.platform.startswith("linux"):
        return linux_keyboard.LinuxKeyboard()
    print(f"[tastiera] sistema {sys.platform} non supportato: comandi da tastiera disattivati")
    return None


def tissue_young_modulus(mesh):
    """Modulo di Young [Pa] di ogni tetraedro secondo TISSUE_YOUNG_MODULUS ed etichette della mesh
    (array (M,)), oppure None se il materiale e' uniforme (YOUNG_MODULUS)."""
    if TISSUE_YOUNG_MODULUS is None:
        return None
    if mesh.tet_tags is None:
        raise RuntimeError("TISSUE_YOUNG_MODULUS richiede una mesh con i tetraedri etichettati")
    missing = set(np.unique(mesh.tet_tags)) - set(TISSUE_YOUNG_MODULUS)
    if missing:
        raise RuntimeError(f"TISSUE_YOUNG_MODULUS non ha un valore per le etichette {sorted(missing)}")
    lookup = np.zeros(max(TISSUE_YOUNG_MODULUS) + 1)
    for tag, value in TISSUE_YOUNG_MODULUS.items():
        lookup[tag] = value
    return lookup[mesh.tet_tags]


def align_trachea(mesh, insertion_axis, up):
    """Ruota e trasla i punti della mesh in modo che l'asse della trachea coincida con la
    direzione di inserimento della sonda (passando per l'origine) e il davanti del paziente
    (MESH_ANTERIOR) sia in alto. Restituisce (punti, posizione dell'imboccatura sull'asse, funzione che
    applica la stessa trasformazione ad altri punti).

    L'imboccatura e' il punto dell'asse all'altezza del primo nodo della trachea che si incontra
    entrando (il taglio della TC in cima non e' perpendicolare all'asse, che e' inclinato)."""
    origin, axis = mesh_utilities.trachea_axis(mesh.points, mesh.tets, mesh.tet_tags, TRACHEA_TAG,
                                               up=up, length=TRACHEA_AXIS_LENGTH)
    rotation = mesh_utilities.frame_rotation(axis, MESH_ANTERIOR, insertion_axis, up)
    points = rotation.apply(mesh.points - origin)            # asse della trachea = insertion_axis
    trachea_nodes = np.unique(mesh.tets[mesh.tet_tags == TRACHEA_TAG])
    mouth_depth = float((points[trachea_nodes] @ insertion_axis).min())
    tilt = math.degrees(math.acos(min(1.0, abs(axis @ np.asarray(up, dtype=float)))))
    print(f"=== Trachea: asse inclinato di {tilt:.1f} gradi sulla verticale della mesh, "
          f"imboccatura riportata all'origine ===")
    points = points - insertion_axis * mouth_depth

    def place(p):
        """stessa trasformazione per altri punti nelle coordinate della mesh (gia' scalati)"""
        return rotation.apply(np.asarray(p, dtype=float) - origin) - insertion_axis * mouth_depth

    return points, np.zeros(3), place


def scope_params(radius):
    """ScopeParams del broncoscopio a partire dalle impostazioni in cima al file."""
    return bronchoscope.ScopeParams(
        radius=radius, length=SCOPE_LENGTH, bending_length=SCOPE_BENDING_LENGTH,
        shaft_element_length=SCOPE_ELEMENT_LENGTH, bending_elements=SCOPE_BENDING_ELEMENTS,
        shaft_bending_stiffness=SHAFT_BENDING_STIFFNESS,
        bending_section_stiffness=BENDING_SECTION_STIFFNESS,
        channel_radius=CHANNEL_RADIUS if CHANNEL_RADIUS is not None else 0.4 * radius,
        density=SCOPE_DENSITY, gravity=SCOPE_GRAVITY, cable_ways=CABLE_WAYS, max_bend_deg=MAX_BEND_DEG,
        max_cable_force=MAX_CABLE_FORCE, cable_slack_deg=CABLE_SLACK_DEG,
        hand_stiffness=HAND_STIFFNESS, hand_angular_stiffness=HAND_ANGULAR_STIFFNESS,
        max_push_offset=HAND_MAX_PUSH_OFFSET, max_roll_offset_deg=HAND_MAX_ROLL_OFFSET_DEG,
        max_cable_rate=CABLE_RATE * DT / DT_REF,
        cable_model=CABLE_MODEL, cable_stiffness_ratio=CABLE_STIFFNESS_RATIO,
        cable_actuation=CABLE_ACTUATION,
        collider=SCOPE_COLLIDER)


def add_deformable_lungs(root, mesh, points, tets, bb_min, size, with_visual, airway=None,
                         airway_collides=True, tree=None):
    """Tessuto deformabile (FEM a tetraedri) con la superficie che collide con lo strumento.
    Restituisce (punti, triangoli di superficie, MechanicalObject) per la telecamera, che segue la
    forma deformata leggendo le posizioni dal MechanicalObject, e il MechanicalObject dei nodi
    dell'albero (None se tree e' None).

    airway = (punti, triangoli) dei tubi delle vie aeree (AIRWAY_COLLIDER), agganciati ai
    tetraedri con una BarycentricMapping: con airway_collides collidono loro al posto della
    superficie dei polmoni, altrimenti sono solo grafica.
    tree = AirwayTree (AIRWAY_COLLIDER = "tree"): i suoi nodi vengono agganciati al tessuto, e la
    superficie dei polmoni non collide."""
    if FIX_OUTER_SURFACE:
        if mesh.tri_tags is None:
            raise RuntimeError("FIX_OUTER_SURFACE richiede i triangoli etichettati nel file della mesh")
        fixed = np.unique(mesh.triangles[np.isin(mesh.tri_tags, OUTER_FACE_TAGS)])
    else:
        height = points[:, UP_AXIS]
        fixed = np.where(height <= bb_min[UP_AXIS] + FIX_BOTTOM_FRACTION * size[UP_AXIS])[0]
    if len(fixed) == 0:
        raise RuntimeError("Nessun nodo da vincolare: aumenta FIX_BOTTOM_FRACTION o controlla UP_AXIS.")

    mass = DENSITY * mesh_utilities.total_volume(points, tets)
    young = tissue_young_modulus(mesh)

    print(f"  polmoni deformabili: {len(fixed)} nodi vincolati")
    if young is not None:
        for tag, name in TISSUE_NAMES.items():
            print(f"  tessuto {tag} {name}: {np.count_nonzero(mesh.tet_tags == tag)} tetraedri, "
                  f"E = {TISSUE_YOUNG_MODULUS[tag]:g} Pa")
    print(f"  massa: {mass:.4g} kg")

    use_cuda = resolve_use_cuda()
    print(f"=== FEM del labirinto su {'GPU (SofaCUDA, CudaVec3f)' if use_cuda else 'CPU (Vec3d)'} ===")
    par = "Parallel" if USE_MULTITHREADING else ""

    maze = root.addChild("Labirinto")
    maze.addObject("EulerImplicitSolver", rayleighStiffness=0.1, rayleighMass=0.1)
    if LINEAR_SOLVER == "direct":
        maze.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
        maze.addObject("MetisOrderingMethod")  # riordino: fattorizzazione LDL molto piu' veloce
    elif LINEAR_SOLVER == "iterative":
        maze.addObject("CGLinearSolver", iterations=CG_ITERATIONS,
                       tolerance=CUDA_CG_TOLERANCE if use_cuda else 1e-9, threshold=1e-12)
    else:
        raise ValueError(f"LINEAR_SOLVER sconosciuto: {LINEAR_SOLVER!r}")
    maze.addObject("TetrahedronSetTopologyContainer", name="topo",
                   position=points.tolist(), tetrahedra=tets.tolist())
    maze.addObject("TetrahedronSetTopologyModifier")
    # con CUDA massa, FEM, vincoli e correzione dei contatti prendono il template CudaVec3f
    # dal MechanicalObject; il FEM su GPU non ha la variante Parallel (MultiThreading)
    maze_dofs = maze.addObject("MechanicalObject", name="dofs",
                               template="CudaVec3f" if use_cuda else "Vec3d", position=points.tolist())
    maze.addObject("UniformMass", totalMass=mass)
    maze.addObject(("" if use_cuda else par) + "TetrahedronFEMForceField", method="large",
                   youngModulus=young.tolist() if young is not None else YOUNG_MODULUS,
                   poissonRatio=POISSON_RATIO)
    maze.addObject("FixedProjectiveConstraint", indices=fixed.tolist())
    if LINEAR_SOLVER == "direct":
        maze.addObject("GenericConstraintCorrection")
    else:
        # ogni nodo viene trattato come indipendente dagli altri, con una cedevolezza
        # (spostamento per unita' di forza) stimata come 1 / (E * lunghezza media degli spigoli)
        if young is None:
            maze.addObject("UncoupledConstraintCorrection",
                           defaultCompliance=1.0 / (YOUNG_MODULUS * mesh_utilities.mean_edge_length(points, tets)))
        else:
            # con tessuti diversi una cedevolezza unica sarebbe sbagliata di ordini di grandezza
            # (la parete della trachea e' 100 volte piu' rigida del parenchima): si calcola nodo
            # per nodo, con E medio e lunghezza media degli spigoli dei tetraedri attorno al nodo
            node_young = mesh_utilities.nodal_values(len(points), tets, young)
            node_edge = mesh_utilities.nodal_edge_length(points, tets)
            maze.addObject("UncoupledConstraintCorrection",
                           compliance=(1.0 / (node_young * node_edge)).tolist())

    # superficie estratta dai tetraedri: usata per collisione e grafica. Con LUNG_LUMEN_ONLY solo
    # le pareti del lume (vedi LUNG_LUMEN_ONLY): triangoli fissi con gli indici dei nodi del
    # labirinto (la topologia non cambia, non serve la mapping topologica)
    tris = mesh_utilities.boundary_triangles(tets, points)
    n_all = len(tris)
    lumen_only = LUNG_LUMEN_ONLY and LUMEN_FACE_TAGS is not None
    surf = maze.addChild("Superficie")
    if lumen_only:
        tris = lumen_triangles(mesh, tris)
        surf.addObject("TriangleSetTopologyContainer", name="topo", triangles=tris.tolist())
        print(f"  collisione solo sul lume: {len(tris)} triangoli su {n_all}")
    else:
        surf.addObject("TriangleSetTopologyContainer", name="topo")
        surf.addObject("TriangleSetTopologyModifier")
        surf.addObject("Tetra2TriangleTopologicalMapping", input="@../topo", output="@topo")
    if use_cuda:
        # collisioni su CPU: copia Vec3d dei nodi del labirinto (PointCollisionModel non esiste
        # in CUDA); le forze di contatto tornano sulla GPU attraverso la mapping
        surf.addObject("MechanicalObject", name="dofs", template="Vec3d")
        surf.addObject("IdentityMapping", input="@../dofs", output="@dofs")
    # Modelli di collisione: vedi WALL_CONTACT. Con MinProximityIntersection si usano solo i
    # triangoli: con anche LineCollisionModel e PointCollisionModel lo stesso contatto veniva
    # creato fino a 3 volte (in prova, spingendo lo strumento contro la carena, 1500 vincoli in
    # gran parte doppi e Gauss-Seidel che non convergeva). LocalMinDistance invece li filtra.
    lungs_collide = tree is None and (airway is None or not airway_collides)
    if lungs_collide:
        _add_wall_collision(surf)
    if airway is not None:
        _add_mapped_airway(maze, airway, use_cuda, with_visual, collide=airway_collides)
    tree_dofs = _add_mapped_tree_nodes(maze, tree, use_cuda) if tree is not None else None
    if with_visual and lumen_only:
        # la superficie di collisione e' solo il lume: la grafica ha un nodo suo con tutta la
        # superficie (esterno dei polmoni compreso). Con CUDA serve una copia Vec3d dei nodi.
        graphics = maze.addChild("Grafica")
        graphics.addObject("TriangleSetTopologyContainer", name="topo",
                           triangles=mesh_utilities.boundary_triangles(tets, points).tolist())
        vis = graphics
        if use_cuda:
            graphics.addObject("MechanicalObject", name="dofs", template="Vec3d")
            graphics.addObject("IdentityMapping", input="@../dofs", output="@dofs")
            vis = graphics.addChild("Visuale")
        vis.addObject("OglModel", name="ogl", color=[0.85, 0.35, 0.35, 0.35])  # semitrasparente
        vis.addObject("IdentityMapping", input="@../dofs", output="@ogl")
    elif with_visual:
        # con CUDA il nodo ha gia' un MechanicalObject (uno solo per nodo): grafica in un figlio,
        # mappata dalla copia Vec3d; senza CUDA resta qui, mappata dai nodi del labirinto
        vis = surf.addChild("Visuale") if use_cuda else surf
        vis.addObject("OglModel", name="ogl", color=[0.85, 0.35, 0.35, 0.35])  # semitrasparente
        vis.addObject("IdentityMapping", input="@../dofs", output="@ogl")

    # pressione uniforme sulla superficie esterna: i triangoli usano direttamente gli indici dei
    # nodi del labirinto, quindi le forze agiscono sui dofs del nodo padre senza mapping
    # (con la superficie esterna vincolata la pressione agirebbe su nodi fermi: non serve)
    if EXTERNAL_PRESSURE and not FIX_OUTER_SURFACE:
        outer, n_boundary = mesh_utilities.outer_surface_triangles(points, tets)
        a, b, c = (points[outer[:, i]] for i in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        print(f"  pressione esterna: {EXTERNAL_PRESSURE:g} Pa su {len(outer)} triangoli esterni "
              f"(su {n_boundary} di superficie totale), area {area * 1e4:.1f} cm^2")
        pressure = maze.addChild("Pressione")
        pressure.addObject("TriangleSetTopologyContainer", name="topo",
                           position=points.tolist(), triangles=outer.tolist())
        if use_cuda:
            # SurfacePressureForceField non esiste in CUDA: agisce su una copia Vec3d dei nodi
            # (stessi indici, quindi i triangoli restano validi) collegata alla GPU dalla mapping
            pressure.addObject("MechanicalObject", name="dofs", template="Vec3d")
            pressure.addObject("IdentityMapping", input="@../dofs", output="@dofs")
        # useTangentStiffness=False: la matrice resta simmetrica, come richiesto da CG e LDL
        pressure.addObject("SurfacePressureForceField", pressure=EXTERNAL_PRESSURE,
                           useTangentStiffness=False)
    return points, tris, maze_dofs, tree_dofs


def _add_wall_collision(node, **kwargs):
    """Modelli di collisione di una parete (WALL_CONTACT): triangoli, e con "lmd" anche spigoli e
    vertici. kwargs (moving, simulated) vanno a tutti i modelli."""
    node.addObject("TriangleCollisionModel", **kwargs)
    if WALL_CONTACT == "lmd":
        node.addObject("LineCollisionModel", **kwargs)
        node.addObject("PointCollisionModel", **kwargs)
    elif WALL_CONTACT != "triangles":
        raise ValueError(f"WALL_CONTACT sconosciuto: {WALL_CONTACT!r} (usa 'triangles' o 'lmd')")


def _cpu_parent(maze, use_cuda):
    """Nodo da cui mappare oggetti Vec3d sul tessuto: il labirinto stesso, o con CUDA una sua
    copia Vec3d (creata una volta sola). La copia non ha topologia: la BarycentricMapping usa i
    tetraedri del padre."""
    if not use_cuda:
        return maze
    copy = maze.getChild("CopiaCPU")
    if copy is None:
        copy = maze.addChild("CopiaCPU")
        copy.addObject("MechanicalObject", name="dofs", template="Vec3d")
        copy.addObject("IdentityMapping", input="@../dofs", output="@dofs")
    return copy


def _add_mapped_airway(maze, airway, use_cuda, with_visual, collide=True):
    """Tubi delle vie aeree che seguono il tessuto deformabile: ogni nodo dei tubi e' agganciato
    al tetraedro che lo contiene (o, se cade nel lume vuoto, al piu' vicino, con coordinate
    baricentriche estrapolate) da una BarycentricMapping. collide = True: collidono con lo
    strumento, e le forze di contatto sui tubi tornano sui nodi del tessuto attraverso la stessa
    mapping (H^T), quindi la correzione dei vincoli del labirinto (Generic o Uncoupled) vale anche
    per loro. collide = False: solo grafica (se with_visual e AIRWAY_SHOW)."""
    points, tris = airway
    if not collide and not (with_visual and AIRWAY_SHOW):
        return
    node = _cpu_parent(maze, use_cuda).addChild("VieAeree")
    node.addObject("MeshTopology", name="topo", position=points.tolist(), triangles=tris.tolist())
    node.addObject("MechanicalObject", name="dofs", template="Vec3d", position=points.tolist())
    if collide:
        _add_wall_collision(node)
    node.addObject("BarycentricMapping", input="@../dofs", output="@dofs")
    if with_visual and AIRWAY_SHOW:
        _add_airway_visual(node, points, tris, mapped=True)


def _add_mapped_tree_nodes(maze, tree, use_cuda):
    """Nodi dell'albero dei bronchi agganciati al tessuto deformabile (BarycentricMapping):
    seguono la deformazione. Restituisce il loro MechanicalObject."""
    node = _cpu_parent(maze, use_cuda).addChild("AlberoNodi")
    dofs = node.addObject("MechanicalObject", name="dofs", template="Vec3d", position=tree.nodes.tolist())
    node.addObject("BarycentricMapping", input="@../dofs", output="@dofs")
    return dofs


def lumen_triangles(mesh, tris):
    """Sottoinsieme di tris (triangoli di superficie dei tetraedri, gia' orientati) che nel file
    della mesh sono marcati con un'etichetta di LUMEN_FACE_TAGS."""
    if mesh.tri_tags is None:
        raise RuntimeError("LUNG_LUMEN_ONLY richiede i triangoli etichettati nel file della mesh")
    marked = mesh.triangles[np.isin(mesh.tri_tags, LUMEN_FACE_TAGS)]
    n = len(mesh.points)

    def keys(t):
        t = np.sort(t, axis=1).astype(np.int64)
        return (t[:, 0] * n + t[:, 1]) * n + t[:, 2]

    keep = np.isin(keys(tris), keys(marked))
    if not keep.any():
        raise RuntimeError(f"nessun triangolo di superficie con etichetta in {LUMEN_FACE_TAGS}")
    return tris[keep]


def outer_triangles(all_tris, lumen_tris):
    """Triangoli di all_tris che non sono in lumen_tris (stessa numerazione dei nodi)."""
    n = int(max(all_tris.max(), lumen_tris.max())) + 1

    def keys(t):
        t = np.sort(t, axis=1).astype(np.int64)
        return (t[:, 0] * n + t[:, 1]) * n + t[:, 2]

    return all_tris[~np.isin(keys(all_tris), keys(lumen_tris))]


def load_airway_collider(place, file=None, inner_only=None, what="collider delle vie aeree"):
    """Superficie del collider semplificato delle vie aeree (file, default AIRWAY_COLLIDER_FILE),
    portata nella scena come la mesh dei polmoni: scala MESH_SCALE e poi 'place' (orientamento e
    posizione). Con inner_only (default AIRWAY_INNER_ONLY) solo la superficie interna dei tubi
    cavi, riconosciuta in uno di due modi:
      - i vertici che coincidono con quelli dei tubi pieni ("tubi/tubi.obj" accanto alla cartella
        dei tubi cavi), se sono almeno il 40% (albero_ATM_001: la meta' esatta);
      - altrimenti con l'albero dei bronchi (AIRWAY_TREE_FILE): airway_tree.inner_wall_triangles
        (albero_ATM_001_v2, dove la parete interna e' stata costruita a parte).
    Restituisce (punti (N, 3) [m], triangoli (M, 3)), con i soli nodi usati, rinumerati."""
    import meshio
    from scipy.spatial import cKDTree
    file = file or AIRWAY_COLLIDER_FILE
    inner_only = AIRWAY_INNER_ONLY if inner_only is None else inner_only
    assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    path = os.path.join(assets, file)
    surface = meshio.read(path)
    points = np.asarray(surface.points, dtype=float)
    tris = np.asarray(surface.cells_dict["triangle"], dtype=np.int64)
    n_all = len(tris)
    method = ""
    if inner_only:
        solid_path = os.path.join(os.path.dirname(os.path.dirname(path)), "tubi", os.path.basename(path))
        inner = np.zeros(len(points), dtype=bool)
        if os.path.exists(solid_path):
            solid = np.asarray(meshio.read(solid_path).points, dtype=float)
            # stesse unita' della mesh (mm): coincidenti entro un micrometro
            inner = cKDTree(solid).query(points)[0] < 1e-3
        if inner.mean() >= 0.4:
            tris = tris[inner[tris].all(axis=1)]
            method = "vertici dei tubi pieni"
        elif AIRWAY_TREE_FILE is not None:
            tree_mm = airway_tree.load_tree(os.path.join(assets, AIRWAY_TREE_FILE), 1.0, lambda p: p,
                                            radius_key=AIRWAY_TREE_RADIUS_KEY)
            tris = tris[airway_tree.inner_wall_triangles(points, tris, tree_mm)]
            method = "riconosciuta con l'albero"
        else:
            raise RuntimeError(f"AIRWAY_INNER_ONLY: la superficie interna di {file} non coincide con "
                               "i tubi pieni e manca AIRWAY_TREE_FILE per riconoscerla")
    used, tris = np.unique(tris, return_inverse=True)
    tris = tris.reshape(-1, 3)
    points = place(points[used] * MESH_SCALE)
    a, b, c = (points[tris[:, i]] for i in range(3))
    edge = np.linalg.norm(np.concatenate([b - a, c - b, a - c]), axis=1)
    print(f"  {what}: {file}, {len(points)} nodi, {len(tris)} triangoli"
          f"{f' (superficie interna, su {n_all}, {method})' if inner_only else ''}, "
          f"lato medio {edge.mean() * 1000:.2f} mm")
    return points, tris


def _add_airway_visual(node, points, tris, mapped):
    """Grafica del collider delle vie aeree (AIRWAY_COLOR) in un figlio di 'node'; mapped = True
    se deve seguire il MechanicalObject di 'node'."""
    vis = node.addChild("VisualeCollider")
    vis.addObject("OglModel", name="ogl", position=points.tolist(), triangles=tris.tolist(),
                  color=AIRWAY_COLOR)
    if mapped:
        vis.addObject("IdentityMapping", input="@../dofs", output="@ogl")


def _add_outer_visual(root, points, tris, info):
    """Solo grafica: la superficie esterna dei polmoni rigidi quando collidono solo le pareti del
    lume (LUNG_LUMEN_ONLY). Con LUNG_MOTION si muove con lo stesso movimento prescritto."""
    used, tris = np.unique(tris, return_inverse=True)
    tris = tris.reshape(-1, 3)
    surface = points[used]
    node = root.addChild("PolmoniEsterno")
    ogl_parent = node
    if LUNG_MOTION is not None:
        # nodi senza solutore spostati da un MotionController, la grafica in un figlio mappato
        dofs = node.addObject("MechanicalObject", name="dofs", template="Vec3d", position=surface.tolist())
        root.addObject(lung_motion.MotionController(LUNG_MOTION(surface, info), dofs,
                                                    name="LungMotionEsterno"))
        ogl_parent = node.addChild("Visuale")
    ogl_parent.addObject("OglModel", name="ogl", position=surface.tolist(), triangles=tris.tolist(),
                         color=[0.85, 0.35, 0.35, 0.35])
    if LUNG_MOTION is not None:
        ogl_parent.addObject("IdentityMapping", input="@../dofs", output="@ogl")


def _add_rigid_surface(root, name, surface, tris, info, collide, color):
    """Superficie rigida di triangoli (nodo 'name' figlio di root), con il movimento prescritto
    LUNG_MOTION se c'e'. collide = True: collide con lo strumento, con la cedevolezza
    LUNG_WALL_STIFFNESS (vedi add_rigid_lungs). color = colore della grafica (None = nessuna).
    Restituisce (MechanicalObject, movimento o None)."""
    motion = LUNG_MOTION(surface, info) if LUNG_MOTION is not None else None
    compliant = collide and LUNG_WALL_STIFFNESS is not None

    node = root.addChild(name)
    if compliant:
        # sistema diagonale (molle indipendenti + massa ai nodi): il gradiente coniugato converge
        # in pochissime iterazioni. Lo smorzamento evita che i nodi vibrino dopo un contatto.
        node.addObject("EulerImplicitSolver", rayleighStiffness=0.1, rayleighMass=0.1)
        node.addObject("CGLinearSolver", iterations=10, tolerance=1e-12, threshold=1e-15)
    node.addObject("MeshTopology", name="topo", position=surface.tolist(), triangles=tris.tolist())
    dofs = node.addObject("MechanicalObject", name="dofs", template="Vec3d", position=surface.tolist())

    target = dofs                   # MechanicalObject che il movimento prescritto sposta
    if compliant:
        # rigidezza di ogni nodo = rigidezza per area * area di superficie del nodo (1/3 dell'area
        # dei triangoli che lo usano): uguale per unita' di area anche dove la mesh e' piu' fitta
        a, b, c = (surface[tris[:, i]] for i in range(3))
        tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        node_area = np.zeros(len(surface))
        for i in range(3):
            np.add.at(node_area, tris[:, i], tri_area / 3.0)
        node_stiffness = LUNG_WALL_STIFFNESS * np.maximum(node_area, 1e-12)
        # massa piccola: con l'integrazione implicita la superficie risponde quasi staticamente
        # (periodo proprio << dt), la massa serve solo a rendere il sistema invertibile
        node_mass = 1e-3 * node_stiffness * DT ** 2
        node.addObject("DiagonalMass", name="massa", vertexMass=node_mass.tolist())
        if motion is not None:
            # riferimento delle molle in un nodo a parte, senza dinamica: lo muove MotionController
            rest = root.addChild("Riposo" + name)
            target = rest.addObject("MechanicalObject", name="dofs", template="Vec3d",
                                    position=surface.tolist())
            node.addObject("RestShapeSpringsForceField", name="pareti", stiffness=node_stiffness.tolist(),
                           external_rest_shape=f"@../Riposo{name}/dofs")
        else:
            node.addObject("RestShapeSpringsForceField", name="pareti", stiffness=node_stiffness.tolist())
        # nodi indipendenti: la correzione disaccoppiata e' esatta. Cedevolezza = spostamento per
        # unita' di forza della molla del nodo
        node.addObject("UncoupledConstraintCorrection", compliance=(1.0 / node_stiffness).tolist())
        _add_wall_collision(node)
    elif collide:
        _add_wall_collision(node, moving=motion is not None, simulated=False)

    if color is not None:
        # grafica in un nodo figlio: anche OglModel e' uno "stato" e un nodo ne puo' avere uno
        # solo (nello stesso nodo del MechanicalObject le molle e il movimento non agivano piu')
        vis = node.addChild("Visuale")
        vis.addObject("OglModel", name="ogl", position=surface.tolist(), triangles=tris.tolist(),
                      color=color)
        if compliant or motion is not None:
            vis.addObject("IdentityMapping", input="@../dofs", output="@ogl")
    if motion is not None:
        root.addObject(lung_motion.MotionController(motion, target, name="Motion" + name))
    return dofs, motion


def add_rigid_lungs(root, points, tets, info, with_visual, mesh=None, airway=None,
                    airway_collides=True, tree=None):
    """Polmoni rigidi: solo la superficie di triangoli (pareti delle vie aeree ed esterno), senza
    materiale. Nessun sistema lineare del tessuto da risolvere e nessuna approssimazione nella
    risposta ai contatti.

    Due varianti (LUNG_WALL_STIFFNESS):
      - None: superficie perfettamente rigida (simulated=False), cede solo lo strumento;
      - un valore: ogni nodo della superficie e' tenuto nella sua posizione da una molla
        indipendente (RestShapeSpringsForceField), cosi' i contatti hanno una piccola cedevolezza
        e il problema dei vincoli resta ben posto anche con lo strumento incastrato.
    Con LUNG_MOTION la posizione a cui tornano i nodi segue un movimento prescritto
    (lung_motion.py): la superficie (o, con le molle, il riferimento delle molle) viene spostata
    a ogni passo da MotionController.

    Con LUNG_LUMEN_ONLY (e una mesh con le facce etichettate, passata in 'mesh') la superficie e'
    solo quella delle pareti del lume.

    airway = (punti, triangoli) dei tubi delle vie aeree (AIRWAY_COLLIDER): con airway_collides
    collidono loro, con la cedevolezza e il movimento descritti sopra, e i polmoni restano solo da
    vedere (si muovono con lo stesso movimento prescritto); altrimenti sono solo grafica.
    tree = AirwayTree (AIRWAY_COLLIDER = "tree"): i polmoni non collidono, e i nodi dell'albero si
    muovono con lo stesso movimento prescritto.

    Restituisce (punti, triangoli, MechanicalObject) della superficie dei polmoni, per la
    telecamera, e il MechanicalObject dei nodi dell'albero (None se fermi o se tree e' None)."""
    # triangoli di superficie con la normale verso il lume (il lato da cui arriva lo strumento);
    # si tengono solo i nodi di superficie, rinumerati
    tris = mesh_utilities.boundary_triangles(tets, points)
    all_tris = tris
    n_all = len(tris)
    lumen_only = LUNG_LUMEN_ONLY and LUMEN_FACE_TAGS is not None and mesh is not None
    if lumen_only:
        tris = lumen_triangles(mesh, tris)       # solo le pareti del lume (vedi LUNG_LUMEN_ONLY)
    lumen_tris = tris
    used, tris = np.unique(tris, return_inverse=True)
    tris = tris.reshape(-1, 3)
    surface = points[used]
    lung_color = [0.85, 0.35, 0.35, 0.35] if with_visual else None

    airway_collides = airway is not None and airway_collides
    dofs, motion = _add_rigid_surface(root, "Labirinto", surface, tris, info,
                                      collide=tree is None and not airway_collides, color=lung_color)
    if with_visual and lumen_only:
        # la grafica mostra anche il resto della superficie (l'esterno dei polmoni), che non
        # collide e non serve alla telecamera
        _add_outer_visual(root, points, outer_triangles(all_tris, lumen_tris), info)
    show_airway = with_visual and AIRWAY_SHOW
    if airway is not None and (airway_collides or show_airway):
        _add_rigid_surface(root, "VieAeree", airway[0], airway[1], info, collide=airway_collides,
                           color=AIRWAY_COLOR if show_airway else None)
    tree_dofs = None
    if tree is not None and LUNG_MOTION is not None:
        # nodi dell'albero senza solutore, spostati dallo stesso movimento prescritto
        tree_dofs = root.addChild("AlberoNodi").addObject(
            "MechanicalObject", name="dofs", template="Vec3d", position=tree.nodes.tolist())
        root.addObject(lung_motion.MotionController(LUNG_MOTION(tree.nodes, info), tree_dofs,
                                                    name="MotionAlbero"))
    compliant = LUNG_WALL_STIFFNESS is not None
    print(f"  polmoni rigidi: {len(surface)} nodi e {len(tris)} triangoli di superficie"
          f"{f' (solo il lume, su {n_all})' if lumen_only else ''}, "
          f"{'collidono i segmenti dei bronchi (albero)' if tree is not None else 'collide il collider delle vie aeree' if airway_collides else 'collidono'}"
          f"{' con cedevolezza di contatto %g Pa/m' % LUNG_WALL_STIFFNESS if compliant else ', perfettamente rigidi'}, "
          f"{'movimento ' + type(motion).__name__ if motion else 'fermi'}")
    return surface, tris, dofs, tree_dofs


def add_tree_contact(root, tree, tree_dofs, scope, radius):
    """Contatto con l'albero dei bronchi (AIRWAY_COLLIDER = "tree", vedi airway_tree.py): un
    vincolo unilaterale per ogni sfera dello strumento e il controller che ne mette il piano sulla
    parete a ogni passo. Va aggiunto dopo i polmoni (il controller deve venire dopo il
    MotionController dell'albero)."""
    clear = np.maximum(tree.radius - radius, AIRWAY_TREE_MIN_CLEARANCE)
    n_spheres = len(scope.geometry.sphere_abscissa)
    planes = airway_tree.add_tree_constraints(root, scope.col_dofs.getContext(), scope.col_dofs,
                                              n_spheres, n_planes=AIRWAY_TREE_PLANES,
                                              n_slots=AIRWAY_TREE_SLOTS)
    root.addObject(airway_tree.TreeContactController(
        tree, tree_dofs, scope.col_dofs, planes, clear,
        reach=AIRWAY_TREE_REACH if AIRWAY_TREE_REACH is not None else np.inf, name="TreeContact"))
    narrow = tree.radius - radius < AIRWAY_TREE_MIN_CLEARANCE
    length = np.linalg.norm(tree.nodes[tree.seg_end] - tree.nodes[tree.seg_start], axis=1)
    print(f"=== Contatto con l'albero dei bronchi: {len(tree.radius)} segmenti, raggio "
          f"{tree.radius.min() * 1000:.2f}-{tree.radius.max() * 1000:.2f} mm, {n_spheres} sfere x "
          f"{AIRWAY_TREE_PLANES} vincoli unilaterali senza attrito ===")
    print(f"  {np.count_nonzero(narrow)} segmenti ({length[narrow].sum() * 1000:.0f} mm su "
          f"{length.sum() * 1000:.0f}) piu' stretti di sonda + {AIRWAY_TREE_MIN_CLEARANCE * 1000:g} mm: "
          f"la sonda li percorre con il centro entro {AIRWAY_TREE_MIN_CLEARANCE * 1000:g} mm dall'asse")


def createScene(root, with_visual=True, with_camera=None):
    """Costruisce la scena: polmoni (o labirinto) rigidi o deformabili, broncoscopio a cavi con il
    suo tubo introduttore, controller dei comandi, misura dei contatti ed eventuale telecamera.

    with_camera: True / False = aggiungi / non aggiungere la telecamera endoscopica;
    None = solo se CAMERA_ENABLED e c'e' l'interfaccia grafica (il training la chiede con True)."""
    if with_camera is None:
        with_camera = CAMERA_ENABLED and with_visual

    # --- Mesh e parametri derivati ---------------------------------------------
    up = np.zeros(3)
    up[UP_AXIS] = 1.0

    mesh = mesh_utilities.load_labeled_tet_mesh(MESH_FILE, MESH_SCALE)
    points, tets = mesh.points, mesh.tets
    # orientamento della sonda all'inizio: entra lungo il suo asse +X, ruotato di
    # PROBE_START_YAW_DEG attorno alla verticale
    q0 = R.from_rotvec(up * math.radians(PROBE_START_YAW_DEG)).as_quat()
    insertion_axis = R.from_quat(q0).apply([1.0, 0.0, 0.0])
    # place = trasformazione da coordinate della mesh (scalate) a scena, per il collider delle vie aeree
    place = lambda p: np.asarray(p, dtype=float)
    if MESH_ALIGN_TRACHEA:
        points, start, place = align_trachea(mesh, insertion_axis, up)
    if MESH_ROTATION_DEG:
        turn = R.from_rotvec(up * math.radians(MESH_ROTATION_DEG))
        points = turn.apply(points)
        place = (lambda f, r: lambda p: r.apply(f(p)))(place, turn)
    if MESH_UPSIDE_DOWN:
        # 180 gradi attorno all'asse Y (quello lungo cui entra la sonda)
        flip = R.from_rotvec([0.0, math.pi, 0.0])
        points = flip.apply(points)
        place = (lambda f, r: lambda p: r.apply(f(p)))(place, flip)
    bb_min, bb_max = points.min(axis=0), points.max(axis=0)
    size = bb_max - bb_min
    diag = float(np.linalg.norm(size))

    radius = PROBE_RADIUS or 0.02 * diag
    # incrementi per passo di simulazione (i valori in cima sono per un passo da DT_REF)
    step_scale = DT / DT_REF
    trans_step = (TRANSLATION_STEP or 0.5 * radius) * step_scale
    rot_step = math.radians(ROTATION_STEP_DEG) * step_scale
    bend_step = BEND_STEP * step_scale

    if MESH_ALIGN_TRACHEA:
        start = start - insertion_axis * 2.0 * radius      # punta appena fuori dall'imboccatura
    elif PROBE_START is None:
        start = (bb_min + bb_max) / 2.0
        start[0] = bb_min[0] - 2.0 * radius
    else:
        start = np.asarray(PROBE_START, dtype=float)
    start_pose = list(start) + list(q0)

    print("=== Labirinto ===")
    print(f"  nodi: {len(points)}  tetraedri: {len(tets)}")
    print(f"  bounding box min: {bb_min}  max: {bb_max}  (dimensioni {size})")
    print(f"=== Punta del broncoscopio all'inizio: {start}, avanzamento {trans_step * 1000:.3f} mm/passo "
          f"({trans_step / DT * 1000:.0f} mm/s), dt {DT * 1000:g} ms, {CONTROL_SUBSTEPS} passi per azione ===")

    # --- Root: plugin, loop, contatti --------------------------------------------
    plugins = [
        "Sofa.Component.AnimationLoop",
        "Sofa.Component.Collision.Detection.Algorithm",
        "Sofa.Component.Collision.Detection.Intersection",
        "Sofa.Component.Collision.Geometry",
        "Sofa.Component.Collision.Response.Contact",
        "Sofa.Component.Constraint.Lagrangian.Correction",
        "Sofa.Component.Constraint.Lagrangian.Solver",
        "Sofa.Component.Constraint.Projective",
        "Sofa.Component.LinearSolver.Direct",
        "Sofa.Component.Mapping.Linear",      # anche SubsetMultiMapping (AIRWAY_COLLIDER = "tree")
        "Sofa.Component.Mapping.NonLinear",
        "Sofa.Component.Mass",
        "Sofa.Component.ODESolver.Backward",
        "Sofa.Component.SolidMechanics.FEM.Elastic",
        "Sofa.Component.StateContainer",
        "Sofa.Component.Topology.Container.Dynamic",
        "Sofa.Component.Topology.Mapping",
        "Sofa.Component.LinearSolver.Iterative",
        "Sofa.Component.MechanicalLoad",
        "Sofa.Component.SolidMechanics.Spring",
        "Sofa.Component.Topology.Container.Constant",
        "Sofa.Metis",
        "BeamAdapter",      # travi dello strumento (BeamInterpolation, AdaptiveBeamForceFieldAndMass)
        "SoftRobots",       # cavi tendinei (CableConstraint)
    ]
    if USE_MULTITHREADING:
        plugins.append("MultiThreading")
    if SCOPE_COLLIDER == "capsules":
        plugins.append("CollisionOBBCapsule")
    # SofaCUDA.Component non va in questa lista: lo carica gia' resolve_use_cuda(), e un
    # RequiredPlugin su un plugin gia' caricato stampa un avviso inutile
    if with_visual:
        plugins += ["Sofa.Component.Visual",
                    "Sofa.GL.Component.Rendering2D",
                    "Sofa.GL.Component.Rendering3D"]
    root.addObject("RequiredPlugin", name="plugins", pluginName=plugins)

    labels = []
    if with_visual:
        root.addObject("VisualStyle", displayFlags="showVisualModels")
        # testo a schermo: 4 righe sullo strumento (BronchoscopeController) + 1 sui contatti
        # (ContactMonitor), aggiornate a ogni passo
        for i in range(5):
            labels.append(root.addObject("OglLabel", name=f"poseLabel{i}", label="",
                                         x=10, y=10 + 22 * i, fontsize=14,
                                         selectContrastingColor=True))

    root.dt = DT
    root.gravity = list(-9.81 * up) if TISSUE_GRAVITY else [0.0, 0.0, 0.0]

    root.addObject("FreeMotionAnimationLoop")
    # computeConstraintForces: espone le forze dei vincoli (contatti e cavi), che servono a
    # ContactMonitor per misurare il contatto con le pareti
    constraint_solver = root.addObject(CONSTRAINT_SOLVER + "ConstraintSolver", name="constraintSolver",
                                       maxIterations=CONSTRAINT_ITERATIONS,
                                       tolerance=CONSTRAINT_TOLERANCE, computeConstraintForces=True)

    par = "Parallel" if USE_MULTITHREADING else ""
    root.addObject("CollisionPipeline")
    root.addObject(par + "BruteForceBroadPhase")
    root.addObject(par + "BVHNarrowPhase")
    # capsula-triangolo esiste solo in NewProximityIntersection (plugin CollisionOBBCapsule)
    if SCOPE_COLLIDER == "capsules":
        intersection = "NewProximityIntersection"
    elif WALL_CONTACT == "lmd":
        intersection = "LocalMinDistance"
    else:
        intersection = "MinProximityIntersection"
    root.addObject(intersection, alarmDistance=ALARM_DISTANCE_RATIO * radius,
                   contactDistance=CONTACT_DISTANCE_RATIO * radius)
    root.addObject("CollisionResponse",
                   response="FrictionContactConstraint", responseParams=f"mu={FRICTION}")

    # --- Polmoni (o labirinto) ------------------------------------------------------
    # airway = tubi delle vie aeree (solo con "mesh"); tree = albero dei bronchi (solo con "tree")
    airway, airway_collides, tree = None, False, None
    if AIRWAY_COLLIDER not in (None, "mesh", "tree"):
        raise ValueError(f"AIRWAY_COLLIDER sconosciuto: {AIRWAY_COLLIDER!r} (usa None, 'mesh' o 'tree')")
    if AIRWAY_COLLIDER == "mesh" and AIRWAY_COLLIDER_FILE is None:
        print(f"  [vie aeree] la mesh {MESH_VARIANT!r} non ha un collider semplificato "
              "(AIRWAY_COLLIDER_FILE): collidono i polmoni")
    elif AIRWAY_COLLIDER == "mesh":
        airway, airway_collides = load_airway_collider(place), True
    elif AIRWAY_COLLIDER == "tree" and AIRWAY_TREE_FILE is None:
        print(f"  [vie aeree] la mesh {MESH_VARIANT!r} non ha un albero dei bronchi "
              "(AIRWAY_TREE_FILE): collidono i polmoni")
    elif AIRWAY_COLLIDER == "tree":
        if SCOPE_COLLIDER != "spheres":
            raise ValueError('AIRWAY_COLLIDER = "tree" richiede SCOPE_COLLIDER = "spheres"')
        tree = airway_tree.load_tree(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", AIRWAY_TREE_FILE),
            MESH_SCALE, place, radius_key=AIRWAY_TREE_RADIUS_KEY)
    if LUNG_RIGID:
        info = lung_motion.SceneInfo(mouth=np.asarray(start, dtype=float),
                                     axis=insertion_axis, up=up)
        wall_points, wall_tris, wall_dofs, tree_dofs = add_rigid_lungs(
            root, points, tets, info, with_visual, mesh=mesh, airway=airway,
            airway_collides=airway_collides, tree=tree)
    else:
        wall_points, wall_tris, wall_dofs, tree_dofs = add_deformable_lungs(
            root, mesh, points, tets, bb_min, size, with_visual, airway=airway,
            airway_collides=airway_collides, tree=tree)

    # --- Broncoscopio ------------------------------------------------------------------
    # strumento + mano + tubo introduttore (bronchoscope.py); la punta parte in "start" e
    # l'inserimento avviene lungo l'asse +X locale di q0 (la direzione PROBE_START_YAW_DEG)
    params = scope_params(radius)
    axis = R.from_quat(q0).apply([1.0, 0.0, 0.0])
    # il tubo introduttore arriva fino a INTRODUCER_GAP dal tessuto (nessun tratto libero)
    tube_end = bronchoscope.introducer_end_for_mesh(points, start, axis, INTRODUCER_GAP)
    scope = bronchoscope.add_bronchoscope(root, start, q0, params, with_visual=with_visual,
                                          introducer_end=tube_end)

    if tree is not None:
        add_tree_contact(root, tree, tree_dofs, scope, radius)

    # tastiera solo con l'interfaccia grafica (in headless / RL si comanda con set_command)
    keyboard = create_keyboard() if with_visual else None
    probe_ctrl = root.addObject(controller.BronchoscopeController(
        scope, up, trans_step, rot_step, bend_step, max_roll=math.radians(MAX_ROLL_DEG),
        labels=labels[:4], print_every=PRINT_EVERY * CONTROL_SUBSTEPS, keyboard=keyboard, name="ScopeController"))

    # misura dei contatti strumento-pareti a fine passo (per il reward e per il testo a schermo)
    root.addObject(contact_monitor.ContactMonitor(
        constraint_solver, scope.col_dofs, scope.geometry.sphere_abscissa,
        CONTACT_TIP_LENGTH or SCOPE_BENDING_LENGTH,
        label=labels[4] if labels else None, name="ContactMonitor"))

    # --- Endoscopio --------------------------------------------------------------------
    if with_camera:
        import endoscope_camera   # import qui: Warp serve solo se la telecamera e' attiva
        # la telecamera vede la superficie dei polmoni (pareti del canale ed esterno, o solo il
        # lume con LUNG_LUMEN_ONLY), orientata con la normale verso il lume
        camera = endoscope_camera.EndoscopeCamera(
            wall_points, wall_tris,
            fov_deg=CAMERA_FOV_DEG,
            light_range=CAMERA_LIGHT_RANGE or 4.0 * radius,
            texture_scale=CAMERA_TEXTURE_SCALE or 2.0 * radius,
            max_distance=diag,          # oltre la diagonale della mesh non c'e' niente da vedere
            lens_offset=radius,         # la posa e' il centro dell'ultima sfera: lente sulla sua faccia
            mottle=CAMERA_MOTTLE, mottle_scale=CAMERA_MOTTLE_SCALE or radius,
            vessels=CAMERA_VESSELS, specular=CAMERA_SPECULAR,
            noise=CAMERA_NOISE, seed=CAMERA_SEED)
        print(f"=== Endoscopio: {CAMERA_RESOLUTION}x{CAMERA_RESOLUTION} px, campo visivo "
              f"{CAMERA_FOV_DEG:g} gradi, raycasting su {camera.device}, resa {CAMERA_RENDERER} ===")
        neural = None
        if CAMERA_RENDERER == "neural":
            import neural_render   # import qui: torch e la rete servono solo con la resa neurale
            checkpoint = NEURAL_CHECKPOINT
            if checkpoint and not os.path.isabs(checkpoint):
                checkpoint = os.path.join(os.path.dirname(os.path.abspath(__file__)), checkpoint)
            # con la GUI la rete gira in un thread a parte (la simulazione non la aspetta);
            # nel training ogni passo aspetta la sua immagine
            try:
                neural = neural_render.NeuralBronchoscopeRenderer(
                    checkpoint, resolution=NEURAL_RESOLUTION, steps=NEURAL_STEPS, solver=NEURAL_SOLVER,
                    seed=NEURAL_SEED, compile=NEURAL_COMPILE, asynchronous=with_visual)
            except (FileNotFoundError, ValueError) as error:
                if not with_visual:
                    raise   # training: meglio fermarsi che addestrare su immagini diverse da quelle volute
                # GUI: la scena si carica comunque, con la resa procedurale
                print("\n" + "!" * 100 + f"\n[endoscopio] resa neurale NON disponibile: {error}\n"
                      "[endoscopio] uso la resa procedurale\n" + "!" * 100 + "\n")
        elif CAMERA_RENDERER != "procedural":
            raise ValueError(f"CAMERA_RENDERER sconosciuto: {CAMERA_RENDERER!r} "
                             "(usa 'procedural' o 'neural')")
        root.addObject(controller.EndoscopeController(
            camera, wall_dofs, probe_ctrl, resolution=CAMERA_RESOLUTION,
            show_window=with_visual and CAMERA_SHOW_WINDOW,
            preview_resolution=CAMERA_PREVIEW_RESOLUTION,
            save_dir=CAMERA_SAVE_DIR, save_every=CAMERA_SAVE_EVERY, every=CONTROL_SUBSTEPS,
            neural=neural, name="EndoscopeController"))
    return root