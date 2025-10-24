import importlib, sys
mods = ['gaze', 'face_module']
for m in mods:
    try:
        importlib.import_module(m)
        print(m + ' import OK')
    except Exception as e:
        print(m + ' import FAILED: ' + str(e))
        sys.exit(1)
print('All imports OK')
