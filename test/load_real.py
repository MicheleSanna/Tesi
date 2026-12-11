# importa scene_maze con MESH_VARIANT e altri parametri sostituiti (il ramo della mesh si valuta all'import)
import sys, types, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # cartella del progetto
sys.path.insert(0, ROOT)


def load_scene(variant="polmoni_realistici", **overrides):
    path = os.path.join(ROOT, "scene_maze.py")
    src = open(path).read()
    src = re.sub(r'^MESH_VARIANT = .*$', f'MESH_VARIANT = {variant!r}', src, count=1, flags=re.M)
    for k, v in overrides.items():
        src, n = re.subn(rf'^{k} = .*$', f'{k} = {v}', src, count=1, flags=re.M)
        if not n:
            raise KeyError(f"parametro {k} non trovato in scene_maze.py")
    mod = types.ModuleType("scene_maze"); mod.__file__ = path
    sys.modules["scene_maze"] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod
