# broncho-sim2real (codice di terze parti)

File copiati senza modifiche da https://github.com/stefanasandei/broncho-sim2real
(commit 5d2b65a6e95039280e35b48ff3efa664fd373c55, 15 novembre 2026), licenza Apache 2.0 (`LICENSE`).

- `unet.py`                  architettura FlowUNet (U-Net a flow matching condizionata dalla profondita')
- `depth_encoding.py`        codifica della profondita' metrica nel formato "BREA" usato in addestramento
- `brea-depth-profile.json`  profilo (quantili) usato da `depth_encoding.py`

Il codice che li usa (caricamento del checkpoint, campionamento ottimizzato su CUDA, integrazione
con la telecamera) e' in `neural_render.py`, nella cartella principale del progetto.

I pesi addestrati (`best.pt`) NON sono inclusi: l'autore non li ha ancora pubblicati.
