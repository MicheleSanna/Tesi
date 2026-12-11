La simulazione esplode per instabilità numerica dei contatti, non perché le forze diventino grandi. Lo conferma quello che hai visto tu: al momento dell'esplosione la forza segnata resta tra −0.8 e 0.8 N.

##Cause
#Già trovate e mitigate

Forza del cavo troppo alta. Il cavo comprime la sezione flessibile oltre il carico di punta (circa 0.55 N), che si piega in modo instabile. Con MAX_CABLE_FORCE = 4.0 è molto meglio.
Spinta della mano troppo forte (fino a circa 1 N), anche questa oltre il carico di punta. HAND_MAX_PUSH_OFFSET = 0.4e-3 aiuta.
Contatto col tubo introduttore rigido. Risolto: il tubo ora è una guida senza collisioni.
UncoupledConstraintCorrection con i polmoni deformabili. È un'approssimazione e con il solutore iterativo dà correzioni sbagliate. Con i polmoni rigidi questo problema non c'è più.
Ancora aperta: polmoni realistici rigidi

Troppi contatti ridondanti nei bronchi stretti. La mesh realistica ha triangoli da circa 1.2 mm, le sfere di collisione dello strumento ne misurano circa 3. Ogni sfera tocca molti triangoli, e in tutto si arriva a 50–100 contatti con normali quasi uguali o opposte. Il problema dei contatti diventa quindi mal condizionato o senza soluzione. Gauss-Seidel non converge e distribuisce le forze a caso tra i contatti, per cui lo strumento riceve impulsi erratici anche se la forza totale è piccola. Più iterazioni, attrito nullo, pareti rigide o più cedevoli e il solutore diretto non hanno risolto: con il solutore lineare non c'entra.
Strumento incastrato. Dove un bronco è più stretto dello strumento, i contatti spingono da lati opposti e non esiste una posizione che li soddisfi tutti.
Probabile, non verificata: contatti attraverso la parete. La parete della trachea è spessa circa 0.94 mm. Se la distanza di rilevamento dei contatti (alarmDistance) è più grande dello spessore, lo strumento "vede" anche la superficie esterna dietro la parete, con normali opposte. Questo peggiorerebbe il punto 5.
Possibili soluzioni
A. Ridurre i contatti ridondanti (la causa principale)

Collisione solo sulle facce del lume (etichette 23 e 45, bronchi e trachea). Toglie la superficie esterna e quindi anche il punto 7. Facile da fare.
Superficie di collisione semplificata. Si decima la mesh (per esempio con pymeshlab) fino a triangoli grandi più o meno come le sfere. La telecamera continua a usare la mesh fine. È la soluzione che mi aspetto più efficace.
alarmDistance e contactDistance più piccole, sotto lo spessore della parete.
Meno sfere di collisione sullo strumento, più distanziate, oppure un modello a segmenti.
Un contatto per sfera: si tiene solo il triangolo più vicino, con un filtro sul cono di angolo in LocalMinDistance o con un filtro personalizzato.
B. Rendere il problema dei contatti più "risolvibile"

Contatti a penalità (molle invece di vincoli). Non c'è più un sistema da risolvere che possa fallire, ma lo strumento entra un po' nella parete e può servire un passo temporale (dt) più piccolo.
Regolarizzare i vincoli, cioè rendere le pareti un po' cedevoli: è già nel codice con LUNG_WALL_STIFFNESS. Da solo non è bastato, ma combinato con A può aiutare.
C. Evitare che lo strumento si incastri

Rilevare i bronchi più stretti dello strumento (dalla mesh, con il diametro del lume) e terminare l'episodio, o vietarli, prima che lo strumento ci entri.
Strumento più sottile, o limitare l'obiettivo dell'RL alle vie aeree abbastanza larghe, che è anche più realistico: un broncoscopio vero non entra nei bronchi piccoli.
D. Lato strumento

Forza del cavo e spinta più basse, smorzamento (Rayleigh) e dt più piccolo. Riducono la frequenza delle esplosioni ma non la causa.
Strumento cinematico (di cui avevamo parlato): è molto più robusto, ma cambia il modello fisico.
E. Protezione per l'RL (consigliata comunque)

Watchdog: se le velocità, le forze o le posizioni diventano anomale o NaN, l'episodio termina con una penalità e si fa il reset. Anche una scena sana ogni tanto esplode, e con l'RL non si può fermare il training per questo.
Cosa farei
Prima A1 + A2 + A3 insieme: una superficie di collisione del solo lume, decimata, con alarmDistance sotto lo spessore della parete. Poi rifarei le prove bendpush e rotpush per vedere se basta. In parallelo aggiungerei il watchdog (E12), che è poco lavoro e serve in ogni caso.

Vuoi che proceda così?